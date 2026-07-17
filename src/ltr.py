"""LTR (LambdaMART) слой: единый источник фич-спеки + обучение LGBMRanker + инференс.

Одна фич-функция `ltr_features` (18 фич на пару query×candidate) обслуживает и
оффлайн-оценку на calibration (`scripts/build_ltr_features.py`, `scripts/tune_ltr_oof.py`,
5-fold OOF), и прод-путь predict (`ltr_predict`: обучаем LGBMRanker на ВСЕХ 500
размеченных calibration, применяем к test-кандидатам). Единый код фич гарантирует,
что OOF-число (0.5738) описывает ровно тот же пайплайн, что собирает answer.csv.

БЕЗ `article_id`/популярности — утечка перекоса GT calibration, запрещено заданием
(README §3.5). Обоснование механизма и OOF-разбор — TODO Фаза 11, README §14.3.

ВАЖНО (перенос): OOF paired-Δ CI накрывает 0 (не значим на 500 запросах). Прод-режим
`rerank.mode=ltr` даёт валидный воспроизводимый answer.csv, но сабмит — осознанная
ставка best-of-7, не значимое улучшение. Дефолт остаётся `mode=blend` (сабмит #1).
"""

from __future__ import annotations

import re
import warnings

import numpy as np

from .dense import DenseRetriever
from .fusion import RRFFusion, scores_to_ranks

_WORD = re.compile(r"[а-яёa-z0-9]+", re.I)

FEAT_NAMES = [
    "rrf_score", "rrf_rank", "cand_pos",
    "bm25_score", "bm25_rank", "char_score", "char_rank",
    "dense_max", "dense_2nd", "dense_gap", "dense_rank",
    "ce_score", "title_overlap",
    "branch_rank_min", "branch_rank_max", "branch_rank_spread",
    "query_nchars", "query_nwords",
]

# Консервативные параметры против переобучения на 500 запросов (фиксированы, НЕ тюним
# per-fold — иначе OOF нечестен). `deterministic`/`force_row_wise` — воспроизводимый
# answer.csv (иначе многопоточная гистограмма может дать байт-разный вывод).
LGB_PARAMS = dict(
    objective="lambdarank", metric="ndcg", n_estimators=300, learning_rate=0.05,
    num_leaves=15, min_child_samples=50, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8, reg_lambda=5.0, random_state=42, n_jobs=-1, verbose=-1,
    deterministic=True, force_row_wise=True,
)


def _toks(s: str) -> set[str]:
    return set(_WORD.findall((s or "").lower()))


def ltr_features(
    fusion: RRFFusion, dense: DenseRetriever, docs, queries: list[str],
    top_idx: np.ndarray, ce_top: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Матрица фич X (nq*top_n, F) + row_aid (article_id каждой строки), выровнено
    по `top_idx` (кандидаты прод-фьюжна). Метки y считает вызывающий (нужны GT).

    Ветки берутся из `fusion.retrievers` в порядке build_fusion = [bm25, char, dense]
    (bge при `enabled` даёт лишние ветки — прод-LTR идёт на дефолте bge_m3.enabled=false).
    """
    nq = len(queries)
    top_n = int(top_idx.shape[1])
    ids = np.array([d.article_id for d in docs])
    title_tok = {i: _toks(d.title) for i, d in enumerate(docs)}

    M = [r.score_matrix(queries) for r in fusion.retrievers]
    R = [scores_to_ranks(m) for m in M]
    fused = fusion.score_matrix(queries)
    R_fu = scores_to_ranks(fused)
    dtop = dense.passage_topk_scores(queries, k=2)              # (nq, ndocs, 2)

    qtok = [_toks(x) for x in queries]
    qlen_c = np.array([len(x) for x in queries], dtype=np.float32)
    qlen_w = np.array([len(_WORD.findall(x)) for x in queries], dtype=np.float32)

    F = len(FEAT_NAMES)
    X = np.zeros((nq * top_n, F), dtype=np.float32)
    row_aid = np.zeros(nq * top_n, dtype=np.int64)

    r = 0
    for qi in range(nq):
        qt = qtok[qi]
        for j in range(top_n):
            didx = int(top_idx[qi, j])
            br = [int(R[b][qi, didx]) for b in range(len(R))]
            dmax = float(dtop[qi, didx, 0])
            d2 = dtop[qi, didx, 1]
            d2 = float(d2) if np.isfinite(d2) else dmax
            ov = (len(qt & title_tok[didx]) / len(qt | title_tok[didx])) if qt else 0.0
            X[r] = [
                float(fused[qi, didx]), float(R_fu[qi, didx]), float(j),
                float(M[0][qi, didx]), float(br[0]),
                float(M[1][qi, didx]), float(br[1]),
                dmax, d2, dmax - d2, float(br[2]),
                float(ce_top[qi, j]), ov,
                float(min(br)), float(max(br)), float(max(br) - min(br)),
                qlen_c[qi], qlen_w[qi],
            ]
            row_aid[r] = int(ids[didx])
            r += 1
    return X, row_aid


def train_ltr(X: np.ndarray, y: np.ndarray, top_n: int, seed: int = 42):
    """LGBMRanker (lambdarank) на всех запросах. group = top_n на запрос."""
    import lightgbm as lgb

    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    nq = len(y) // top_n
    params = {**LGB_PARAMS, "random_state": seed}
    model = lgb.LGBMRanker(**params)
    model.fit(X, y, group=[top_n] * nq)
    return model


def ltr_predict(cfg, docs, queries: list[str], fusion: RRFFusion,
                dense: DenseRetriever, final_k: int = 10) -> list[list[int]]:
    """Прод-путь LTR: обучить на ВСЕХ размеченных calibration, применить к `queries`.

    CE считается и для calibration (обучение), и для test (применение) — 2× инференс
    reranker'а относительно blend-пути. Детерминированно (пины + deterministic LGB).
    """
    from .data import load_calibration
    from .rerank import CrossEncoderReranker, ce_materials

    rr = cfg["rerank"]
    top_n = int(cfg["fusion"]["top_n"])
    seed = cfg.get("seed", 42)

    ce = CrossEncoderReranker(
        rr["model_name"], rr.get("model_revision"),
        batch_size=rr.get("batch_size", 64), device=cfg["dense"].get("device"),
        max_length=rr.get("max_length", 512),
    )

    # --- обучающая выборка: все 500 calibration с GT-метками ---
    cal = load_calibration(path=cfg["paths"].get("calibration"))
    cal_q = cal["query_text"].tolist()
    cal_gt = [set(int(x) for x in g) for g in cal["ground_truth"].tolist()]
    c_top, _, c_ce = ce_materials(fusion, dense, ce, cal_q, top_n=top_n)
    Xc, aidc = ltr_features(fusion, dense, docs, cal_q, c_top, c_ce)
    yc = np.array(
        [1 if int(a) in cal_gt[i // top_n] else 0 for i, a in enumerate(aidc)],
        dtype=np.int32,
    )
    model = train_ltr(Xc, yc, top_n, seed)

    # --- применение к целевым запросам (test) ---
    t_top, _, t_ce = ce_materials(fusion, dense, ce, queries, top_n=top_n)
    Xt, aidt = ltr_features(fusion, dense, docs, queries, t_top, t_ce)
    nqt = len(queries)
    scores = model.predict(Xt, validate_features=False).reshape(nqt, top_n)
    aidm = aidt.reshape(nqt, top_n)
    return [
        [int(aidm[qi, j]) for j in np.argsort(-scores[qi])[:final_k]]
        for qi in range(nqt)
    ]
