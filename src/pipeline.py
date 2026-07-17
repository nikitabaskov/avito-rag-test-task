"""Пайплайн retrieval: запрос → ранжированный список article_id.

Фаза 3 — baseline-режим: один лексический ретривер (BM25 или char-TFIDF).
Фьюжн/reranker подключаются позже (Фазы 5–6). Общий контракт: объект с методом
`score_matrix(queries) -> np.ndarray[n_queries, n_docs]` и полем `article_ids`.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Retriever(Protocol):
    article_ids: np.ndarray

    def score_matrix(self, queries: list[str]) -> np.ndarray: ...


def rank_all(
    retriever: Retriever, queries: list[str], top_k: int = 50
) -> list[list[int]]:
    """Топ-`top_k` article_id для каждого запроса (по убыванию скора)."""
    scores = retriever.score_matrix(list(queries))
    ids = retriever.article_ids
    order = np.argsort(-scores, axis=1)[:, :top_k]
    return [[int(ids[i]) for i in row] for row in order]
