"""Cross-encoder reranker (TODO Фаза 6).

Финальная полировка топа: cross-encoder оценивает пары `query × (title + лучший чанк)`
для top-N кандидатов фьюжна, пересортировывает, отдаёт top-10.

Тяжёлый, но применяется только к N кандидатам × 500 запросов — на GPU быстро.
Лучший чанк кандидата берём по dense-сходству (DenseRetriever.best_passage_idx).
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import CrossEncoder

from .dense import DenseRetriever
from .fusion import RRFFusion
from .preprocess import preprocess_query


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        batch_size: int = 64,
        device: str | None = None,
        max_length: int = 512,
    ):
        self.model = CrossEncoder(
            model_name, revision=revision, max_length=max_length, device=device
        )
        self.batch_size = batch_size

    def score(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        if not pairs:
            return np.array([], dtype=np.float32)
        return np.asarray(
            self.model.predict(
                pairs, batch_size=self.batch_size, show_progress_bar=False
            ),
            dtype=np.float32,
        )


def ce_materials(
    fusion: RRFFusion,
    dense: DenseRetriever,
    reranker: CrossEncoderReranker,
    queries: list[str],
    top_n: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Сырьё для CE-blend: (top_idx, fusion_scores_top, ce_scores_top).

    Считаем CE один раз; смешение по λ потом дёшево (без повторного инференса).
    """
    fused = fusion.score_matrix(queries)
    top_idx = np.argsort(-fused, axis=1)[:, :top_n]
    best_pass = dense.best_passage_idx(queries)
    pairs: list[tuple[str, str]] = []
    for qi, query in enumerate(queries):
        qn = preprocess_query(query)
        for di in top_idx[qi]:
            pairs.append((qn, dense.passages_raw[best_pass[qi, di]]))
    ce = reranker.score(pairs).reshape(len(queries), top_n)
    fus_top = np.take_along_axis(fused, top_idx, axis=1)
    return top_idx, fus_top, ce


def ce_materials_multi(
    fusion: RRFFusion,
    dense: DenseRetriever,
    reranker: CrossEncoderReranker,
    queries: list[str],
    top_n: int = 100,
    m: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Multi-passage сырьё: (top_idx, fus_top, ce_pass).

    ce_pass: (nq × top_n × m) сырые CE-скоры top-m пассажей каждого кандидата;
    NaN в пустых слотах. Агрегация (max/mean/logsumexp/blend) — дёшево поверх,
    CE-инференс один раз. m=1 воспроизводит одно-пассажный ce_materials.
    """
    fused = fusion.score_matrix(queries)
    top_idx = np.argsort(-fused, axis=1)[:, :top_n]           # (nq, top_n)
    pass_idx = dense.top_passages_idx(queries, m)             # (nq, n_docs, m)
    # выбрать пассажи только кандидатов фьюжна
    cand = np.take_along_axis(pass_idx, top_idx[:, :, None], axis=1)  # (nq, top_n, m)

    nq = len(queries)
    pairs: list[tuple[str, str]] = []
    meta: list[tuple[int, int, int]] = []
    for qi in range(nq):
        qn = preprocess_query(queries[qi])
        for j in range(top_n):
            for mm in range(m):
                pj = int(cand[qi, j, mm])
                if pj >= 0:
                    pairs.append((qn, dense.passages_raw[pj]))
                    meta.append((qi, j, mm))
    scores = reranker.score(pairs)

    ce_pass = np.full((nq, top_n, m), np.nan, dtype=np.float32)
    for (qi, j, mm), s in zip(meta, scores):
        ce_pass[qi, j, mm] = s
    fus_top = np.take_along_axis(fused, top_idx, axis=1)
    return top_idx, fus_top, ce_pass


def agg_ce(ce_pass: np.ndarray, method: str = "max", alpha: float = 0.5) -> np.ndarray:
    """Свернуть (nq × top_n × m) в (nq × top_n). NaN-слоты игнорируются.

    method: `max` (одно-пассажный эквивалент), `mean`, `logsumexp`,
    `blend` = α·max + (1−α)·mean.
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN строк нет (top_idx валиден)
        if method == "max":
            return np.nanmax(ce_pass, axis=2)
        if method == "mean":
            return np.nanmean(ce_pass, axis=2)
        if method == "blend":
            return alpha * np.nanmax(ce_pass, axis=2) + (1 - alpha) * np.nanmean(ce_pass, axis=2)
        if method == "logsumexp":
            mx = np.nanmax(ce_pass, axis=2, keepdims=True)
            ex = np.exp(ce_pass - mx)                     # NaN остаётся NaN
            s = np.nansum(ex, axis=2)
            return (mx[..., 0] + np.log(s))
    raise ValueError(f"agg method {method!r} не поддержан")


def _minmax(x: np.ndarray) -> np.ndarray:
    lo = x.min(axis=1, keepdims=True)
    hi = x.max(axis=1, keepdims=True)
    return (x - lo) / np.clip(hi - lo, 1e-9, None)


def ce_blend_predict(
    ids: np.ndarray,
    top_idx: np.ndarray,
    fus_top: np.ndarray,
    ce_top: np.ndarray,
    lam: float,
    final_k: int = 10,
) -> list[list[int]]:
    """Смешать fusion и CE (min-max норм per-query): (1-λ)·fusion + λ·CE, top-k."""
    blended = (1 - lam) * _minmax(fus_top) + lam * _minmax(ce_top)
    order = np.argsort(-blended, axis=1)[:, :final_k]
    return [[int(ids[top_idx[qi, j]]) for j in order[qi]] for qi in range(len(order))]


def rerank_predict(
    fusion: RRFFusion,
    dense: DenseRetriever,
    reranker: CrossEncoderReranker,
    queries: list[str],
    top_n: int = 100,
    final_k: int = 10,
) -> list[list[int]]:
    """Полный пайплайн retrieve→fuse→rerank: top-`final_k` article_id на запрос."""
    fused = fusion.score_matrix(queries)
    ids = fusion.article_ids
    top_idx = np.argsort(-fused, axis=1)[:, :top_n]      # индексы доков (nq × top_n)
    best_pass = dense.best_passage_idx(queries)           # (nq × n_docs)

    # Плоский список пар для одного batched-инференса.
    pairs: list[tuple[str, str]] = []
    for qi, query in enumerate(queries):
        qn = preprocess_query(query)
        for di in top_idx[qi]:
            pairs.append((qn, dense.passages_raw[best_pass[qi, di]]))
    scores = reranker.score(pairs)

    preds: list[list[int]] = []
    n = top_idx.shape[1]
    for qi in range(len(queries)):
        s = scores[qi * n : (qi + 1) * n]
        order = np.argsort(-s)[:final_k]
        preds.append([int(ids[top_idx[qi, j]]) for j in order])
    return preds
