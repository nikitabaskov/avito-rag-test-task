"""Query-to-query label propagation (supervised на calibration, TODO Фаза 12).

Идея (ревью итерации 4): для целевого запроса найти ближайшие РАЗМЕЧЕННЫЕ запросы
и агрегировать их ground_truth, взвешенно по похожести запросов → per-article
propagation-скор. Смешать с базовым retrieval-скором (CE-blend). Это не hardcode по
query_id (README §3.5 запрещает), а обычное supervised-обучение на выданных метках:
модель = «запросы, похожие на этот, релевантны статьям X» — обобщается на новые тексты.

Backend похожести пробрасывается снаружи (векторы запросов): dense (RoSBERTa, прод,
сильнее) или char-tfidf (offline-пробник без HF-весов). Ядро от backend не зависит.

ВАЖНО (перенос на test): все GT calibration лежат в 79 уникальных статьях. OOF на
calibration оптимистичен — целевой GT held-out запроса тоже в этих 79. На test часть
истинных статей может быть ВНЕ этого множества → propagation даст 0/шум. Поэтому
смешиваем с общим retriever'ом (не заменяем), и оцениваем только OOF по группам-запросам.
"""

from __future__ import annotations

import numpy as np


def minmax_rows(x: np.ndarray) -> np.ndarray:
    """Per-query min-max в [0,1] (как в CE-blend). Плоская строка → нули."""
    lo = x.min(axis=1, keepdims=True)
    hi = x.max(axis=1, keepdims=True)
    return (x - lo) / np.clip(hi - lo, 1e-9, None)


def cosine_sim(target, source) -> np.ndarray:
    """Cosine (n_target, n_source). Принимает dense или sparse (sklearn); L2-норма."""
    from sklearn.preprocessing import normalize

    tn = normalize(target)
    sn = normalize(source)
    sim = tn @ sn.T
    return sim.toarray() if hasattr(sim, "toarray") else np.asarray(sim)


def propagate(sim: np.ndarray, source_gts: list[set[int]], k: int = 10,
              temp: float = 1.0, self_mask: np.ndarray | None = None,
              ) -> list[dict[int, float]]:
    """Для каждого target-запроса: article_id → взвешенный голос соседей.

    sim: (n_target, n_source). source_gts: GT каждого source-запроса. Берём top-k
    соседей по похожести, вес = sim**temp (temp>1 заостряет на ближайших). self_mask:
    булев (n_target, n_source) — какие пары запрещены (тот же запрос), их sim→−inf.
    """
    if self_mask is not None:
        sim = np.where(self_mask, -np.inf, sim)
    out: list[dict[int, float]] = []
    for i in range(sim.shape[0]):
        s = sim[i]
        idx = np.argsort(-s)[:k]
        acc: dict[int, float] = {}
        for j in idx:
            w = float(s[j])
            if not np.isfinite(w) or w <= 0.0:
                continue
            w = w ** temp
            for a in source_gts[int(j)]:
                acc[a] = acc.get(a, 0.0) + w
        out.append(acc)
    return out


def prop_to_candidate_matrix(prop: list[dict[int, float]], aid: np.ndarray) -> np.ndarray:
    """Разложить propagation-словари на матрицу (nq, top_n) под кандидатов aid."""
    nq, top_n = aid.shape
    out = np.zeros((nq, top_n), dtype=np.float32)
    for qi in range(nq):
        p = prop[qi]
        if not p:
            continue
        for j in range(top_n):
            out[qi, j] = p.get(int(aid[qi, j]), 0.0)
    return out


def blend(base: np.ndarray, prop_cand: np.ndarray, mu: float) -> np.ndarray:
    """(1-μ)·minmax(base) + μ·minmax(prop) per-query. Реранк только кандидатов."""
    return (1.0 - mu) * minmax_rows(base) + mu * minmax_rows(prop_cand)


def preds_from_scores(score_mat: np.ndarray, aid: np.ndarray, k: int = 10) -> list[list[int]]:
    """top-k article_id по строке скоров."""
    out = []
    for qi in range(score_mat.shape[0]):
        order = np.argsort(-score_mat[qi])[:k]
        out.append([int(aid[qi, j]) for j in order])
    return out


def freq_from_gts(gts: list[set[int]]) -> dict[int, int]:
    """Глобальная частота article_id в разметке (для lift-знаменателя)."""
    freq: dict[int, int] = {}
    for g in gts:
        for a in g:
            freq[a] = freq.get(a, 0) + 1
    return freq


def freq_matrix(freq: dict[int, int], aid: np.ndarray) -> np.ndarray:
    """Матрица (nq, top_n) глобальных частот под кандидатов aid."""
    out = np.zeros(aid.shape, dtype=np.float32)
    for qi in range(aid.shape[0]):
        for j in range(aid.shape[1]):
            out[qi, j] = freq.get(int(aid[qi, j]), 0)
    return out


def label_prop_predict(cfg, docs, queries: list[str], fusion, dense,
                       final_k: int = 10, mu: float = 0.4, k: int = 10,
                       temp: float = 2.0, beta: float = 1.0, alpha: float = 1.0,
                       ) -> list[list[int]]:
    """Прод-путь marginal-free label propagation (§3.5-compliant, итерация 4).

    Для каждого целевого запроса: ближайшие РАЗМЕЧЕННЫЕ calibration-запросы (dense
    query-похожесть) → взвешенный голос их GT → per-article prop. Делим на глобальную
    частоту статьи (lift = prop/(freq+α)^β) — убираем popularity-marginal концентрации
    (запрещённый §3.5), оставляем чистый query-conditional сигнал. Смешиваем с CE-blend.

    β=1 (дефолт) = полное подавление marginal. Гиперпараметры μ/k/temp — из nested-CV.
    """
    from .data import load_calibration
    from .rerank import CrossEncoderReranker, ce_materials

    lam = cfg["rerank"].get("blend_lambda", 0.4)
    top_n = int(cfg["fusion"]["top_n"])

    ce = CrossEncoderReranker(
        cfg["rerank"]["model_name"], cfg["rerank"].get("model_revision"),
        batch_size=cfg["rerank"].get("batch_size", 64), device=cfg["dense"].get("device"),
        max_length=cfg["rerank"].get("max_length", 512),
    )

    # --- база: CE-blend на кандидатах целевых запросов ---
    t_top, t_fus, t_ce = ce_materials(fusion, dense, ce, queries, top_n=top_n)
    art_ids = np.asarray(fusion.article_ids)
    aid = art_ids[t_top]                                    # (nqt, top_n) article_id
    base = (1.0 - lam) * minmax_rows(t_fus) + lam * minmax_rows(t_ce)

    # --- propagation от всех размеченных calibration-запросов ---
    cal = load_calibration(path=cfg["paths"].get("calibration"))
    cal_q = cal["query_text"].tolist()
    cal_gt = [set(int(x) for x in g) for g in cal["ground_truth"].tolist()]
    sim = cosine_sim(dense.encode_queries(queries), dense.encode_queries(cal_q))
    prop = propagate(sim, cal_gt, k=k, temp=temp)
    prop_cand = prop_to_candidate_matrix(prop, aid)

    # --- marginal-free lift + blend ---
    freq = freq_matrix(freq_from_gts(cal_gt), aid)
    lift = prop_cand / np.power(freq + alpha, beta)
    blended = blend(base, lift, mu)
    return preds_from_scores(blended, aid, final_k)
