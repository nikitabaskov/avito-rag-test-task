"""Reciprocal Rank Fusion (TODO Фаза 5).

Объединяем ранги нескольких ретриверов (BM25 + char-TFIDF + dense):

    score(d) = Σ_r  w_r * [rank_r(d) ≤ cutoff] / (k + rank_r(d))

RRF робастен — не требует калибровки шкал score разных ретриверов, работает
с рангами. `cutoff` отсекает хвост (док вне top-cutoff ретривера вклада не даёт),
чтобы шум по нулевым скорам (BM25/char-TFIDF зануляют много доков) не мешал.

Работаем на матрицах скоров (n_queries × n_docs) — корпус 793, всё в памяти.
"""

from __future__ import annotations

import numpy as np

from .pipeline import Retriever


def scores_to_ranks(scores: np.ndarray) -> np.ndarray:
    """1-based ранги по убыванию скора для каждого запроса (n_queries × n_docs)."""
    order = np.argsort(-scores, axis=1)
    ranks = np.empty_like(order)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, scores.shape[1] + 1)
    return ranks


def rrf_fuse(
    score_matrices: list[np.ndarray],
    weights: list[float] | None = None,
    k: int = 60,
    cutoff: int | None = 100,
) -> np.ndarray:
    """Слить матрицы скоров ретриверов в единую RRF-матрицу (выше = лучше)."""
    if weights is None:
        weights = [1.0] * len(score_matrices)
    fused = np.zeros_like(score_matrices[0], dtype=np.float32)
    for scores, w in zip(score_matrices, weights):
        ranks = scores_to_ranks(scores)
        contrib = w / (k + ranks).astype(np.float32)
        if cutoff is not None:
            contrib = np.where(ranks <= cutoff, contrib, 0.0)
        fused += contrib
    return fused


class RRFFusion:
    """Ретривер-обёртка: фьюжн нескольких ретриверов через RRF.

    Совместим с `pipeline.rank_all` (даёт `score_matrix` + `article_ids`).
    Все под-ретриверы обязаны иметь одинаковый порядок `article_ids`.
    """

    def __init__(
        self,
        retrievers: list[Retriever],
        weights: list[float] | None = None,
        k: int = 60,
        cutoff: int | None = 100,
    ):
        self.retrievers = retrievers
        self.weights = weights
        self.k = k
        self.cutoff = cutoff
        self.article_ids = retrievers[0].article_ids

    def score_matrix(self, queries: list[str]) -> np.ndarray:
        mats = [r.score_matrix(queries) for r in self.retrievers]
        return rrf_fuse(mats, self.weights, self.k, self.cutoff)
