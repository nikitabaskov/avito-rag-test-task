"""Dense bi-encoder retrieval (TODO Фаза 4).

sentence-transformers, эмбеддинги статей (title + heading-aware чанки) и запросов,
косинус brute-force numpy (корпус 793 — матрица тривиальна, FAISS не нужен).

Score статьи = max по её пассажам (title + чанки). Каждый чанк несёт контекст:
`title . heading . text` — заголовок ценнее слепого окна для HTML-справки.

e5-семейство требует префиксы `query:` / `passage:` — задаются в конфиге.
Ревизии моделей пиним для воспроизводимости (config `model_revision`).
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from .preprocess import ArticleDoc, preprocess_query


def _chunk_passage(title: str, heading: str | None, text: str) -> str:
    parts = [title]
    if heading:
        parts.append(heading)
    if text:
        parts.append(text)
    return ". ".join(p for p in parts if p)


class DenseRetriever:
    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
        batch_size: int = 32,
        device: str | None = None,
        max_seq_length: int | None = None,
    ):
        self.model = SentenceTransformer(model_name, revision=revision, device=device)
        if max_seq_length:
            self.model.max_seq_length = max_seq_length
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.batch_size = batch_size
        self.article_ids: np.ndarray | None = None
        self._emb: np.ndarray | None = None          # (n_passages, dim), L2-норм
        self._starts: np.ndarray | None = None        # начала пассажей каждой статьи
        self.passages_raw: list[str] = []             # текст пассажей без префикса (для reranker)

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

    def fit(self, docs: list[ArticleDoc]) -> "DenseRetriever":
        self.article_ids = np.array([d.article_id for d in docs])
        passages: list[str] = []
        raw: list[str] = []
        starts: list[int] = []
        for d in docs:
            starts.append(len(passages))
            raw.append(d.title)  # чистый title-пассаж
            passages.append(self.passage_prefix + d.title)
            for c in d.chunks:
                txt = _chunk_passage(d.title, c.heading, c.text)
                raw.append(txt)
                passages.append(self.passage_prefix + txt)
        self._starts = np.array(starts, dtype=np.int64)
        self.passages_raw = raw
        self._emb = self._encode(passages)
        return self

    def score_matrix(self, queries: list[str]) -> np.ndarray:
        """(n_queries × n_docs): max косинус по пассажам каждой статьи."""
        q = [self.query_prefix + preprocess_query(x) for x in queries]
        qemb = self._encode(q)                       # (nq, dim)
        sims = qemb @ self._emb.T                     # (nq, n_passages)
        # max по пассажам каждой статьи (пассажи contiguous по статьям)
        return np.maximum.reduceat(sims, self._starts, axis=1)

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        """L2-норм эмбеддинги запросов (query-префикс + preprocess). Для query-to-query
        похожести (label propagation) — тот же энкодинг, что в score_matrix."""
        return self._encode([self.query_prefix + preprocess_query(x) for x in queries])

    def best_passage_idx(self, queries: list[str]) -> np.ndarray:
        """(n_queries × n_docs): индекс лучшего пассажа статьи для запроса.

        Нужен reranker'у: `passages_raw[idx]` = title+heading+чанк с макс. dense-сходством.
        """
        q = [self.query_prefix + preprocess_query(x) for x in queries]
        sims = self._encode(q) @ self._emb.T
        n = len(self._starts)
        npass = sims.shape[1]
        out = np.empty((len(queries), n), dtype=np.int64)
        for a in range(n):
            s = int(self._starts[a])
            e = int(self._starts[a + 1]) if a + 1 < n else npass
            out[:, a] = s + np.argmax(sims[:, s:e], axis=1)
        return out

    def passage_topk_scores(self, queries: list[str], k: int = 2) -> np.ndarray:
        """(n_queries × n_docs × k): top-k косинусов пассажей статьи, убыв.

        Для LTR-фич: dense_max (k=0), dense_2nd (k=1), их разрыв — сигнал «одна
        секция совпала случайно» vs «статья вся про запрос». Недостающие слоты = NaN.
        """
        q = [self.query_prefix + preprocess_query(x) for x in queries]
        sims = self._encode(q) @ self._emb.T
        n = len(self._starts)
        npass = sims.shape[1]
        out = np.full((len(queries), n, k), np.nan, dtype=np.float32)
        for a in range(n):
            s = int(self._starts[a])
            e = int(self._starts[a + 1]) if a + 1 < n else npass
            block = np.sort(sims[:, s:e], axis=1)[:, ::-1]      # убыв.
            kk = min(k, e - s)
            out[:, a, :kk] = block[:, :kk]
        return out

    def top_passages_idx(self, queries: list[str], m: int = 3) -> np.ndarray:
        """(n_queries × n_docs × m): глобальные индексы top-m пассажей статьи.

        Для multi-passage CE: reranker увидит несколько секций длинной статьи, а не
        только лучшую по dense (баг: dense мог выбрать не ту секцию, README §3.4).
        Пустые слоты (у статьи < m пассажей) = -1. Порядок внутри m неважен —
        агрегация (max/mean/logsumexp) симметрична.
        """
        q = [self.query_prefix + preprocess_query(x) for x in queries]
        sims = self._encode(q) @ self._emb.T             # (nq, n_passages)
        n = len(self._starts)
        npass = sims.shape[1]
        out = np.full((len(queries), n, m), -1, dtype=np.int64)
        for a in range(n):
            s = int(self._starts[a])
            e = int(self._starts[a + 1]) if a + 1 < n else npass
            cnt = e - s
            k = min(m, cnt)
            block = sims[:, s:e]                          # (nq, cnt)
            top = np.argpartition(-block, k - 1, axis=1)[:, :k]  # (nq, k), без сортировки
            out[:, a, :k] = s + top
        return out

    def search(self, query: str, top_k: int = 50) -> list[tuple[int, float]]:
        scores = self.score_matrix([query])[0]
        order = np.argsort(-scores)[:top_k]
        return [(int(self.article_ids[i]), float(scores[i])) for i in order]
