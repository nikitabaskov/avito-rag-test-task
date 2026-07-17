"""Лексические ретриверы (TODO Фаза 3).

Две дополняющие ветки над очищенным текстом статей:

- **BM25** (bm25s) по лемматизированным `title` и `body_text`, отдельные индексы
  с весом title (буст). Лемматизация pymorphy3 чинит словоформы.
- **char n-gram TF-IDF** (`analyzer='char_wb'`, ngram 3–5) по нормализованному
  (нелемматизированному) тексту — ловит опечатки/разговорные формы, которые
  лемматизация не чинит («возрат», «прийдут»).

Обе отдают полный вектор скоров по корпусу (793 статьи — brute-force тривиален),
дальше идут в RRF (Фаза 5). Здесь же — baseline-ранжирование каждой по отдельности.
"""

from __future__ import annotations

import bm25s
import numpy as np
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer

from .preprocess import ArticleDoc, lemmatize_text, preprocess_query


def _lemmatize_corpus(texts: list[str]) -> list[list[str]]:
    return [lemmatize_text(t).split() for t in texts]


class BM25Retriever:
    """BM25 по title+body с бустом title. Два индекса, взвешенная сумма скоров."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, title_weight: float = 2.0):
        self.k1 = k1
        self.b = b
        self.title_weight = title_weight
        self.article_ids: np.ndarray | None = None
        self._title_bm25: bm25s.BM25 | None = None
        self._body_bm25: bm25s.BM25 | None = None
        self._n: int = 0

    def fit(self, docs: list[ArticleDoc]) -> "BM25Retriever":
        self.article_ids = np.array([d.article_id for d in docs])
        self._n = len(docs)
        title_tokens = _lemmatize_corpus([d.title for d in docs])
        body_tokens = _lemmatize_corpus([d.body_text for d in docs])
        self._title_bm25 = bm25s.BM25(k1=self.k1, b=self.b)
        self._title_bm25.index(title_tokens, show_progress=False)
        self._body_bm25 = bm25s.BM25(k1=self.k1, b=self.b)
        self._body_bm25.index(body_tokens, show_progress=False)
        return self

    def _full_scores(self, bm25: bm25s.BM25, query_tokens: list[list[str]]) -> np.ndarray:
        """Плотная матрица скоров (n_queries × n_docs) в порядке корпуса."""
        idx, sc = bm25.retrieve(
            query_tokens, k=self._n, return_as="tuple", show_progress=False
        )
        out = np.zeros((len(query_tokens), self._n), dtype=np.float32)
        rows = np.arange(len(query_tokens))[:, None]
        out[rows, idx] = sc
        return out

    def score_matrix(self, queries: list[str]) -> np.ndarray:
        """Взвешенная сумма скоров title/body по всем запросам."""
        qtok = [lemmatize_text(preprocess_query(q)).split() or [""] for q in queries]
        title = self._full_scores(self._title_bm25, qtok)
        body = self._full_scores(self._body_bm25, qtok)
        return self.title_weight * title + body

    def search(self, query: str, top_k: int = 50) -> list[tuple[int, float]]:
        scores = self.score_matrix([query])[0]
        order = np.argsort(-scores)[:top_k]
        return [(int(self.article_ids[i]), float(scores[i])) for i in order]


class CharTfidfRetriever:
    """char_wb n-gram TF-IDF, косинус (tfidf L2-нормирован → dot = cosine)."""

    def __init__(self, ngram_range: tuple[int, int] = (3, 5), analyzer: str = "char_wb"):
        self.vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range)
        self.article_ids: np.ndarray | None = None
        self._matrix: spmatrix | None = None

    @staticmethod
    def _doc_text(d: ArticleDoc) -> str:
        return f"{d.title} {d.body_text}".lower()

    def fit(self, docs: list[ArticleDoc]) -> "CharTfidfRetriever":
        self.article_ids = np.array([d.article_id for d in docs])
        corpus = [self._doc_text(d) for d in docs]
        self._matrix = self.vectorizer.fit_transform(corpus)
        return self

    def score_matrix(self, queries: list[str]) -> np.ndarray:
        q = [preprocess_query(x).lower() for x in queries]
        qvec = self.vectorizer.transform(q)
        return (qvec @ self._matrix.T).toarray().astype(np.float32)

    def search(self, query: str, top_k: int = 50) -> list[tuple[int, float]]:
        scores = self.score_matrix([query])[0]
        order = np.argsort(-scores)[:top_k]
        return [(int(self.article_ids[i]), float(scores[i])) for i in order]
