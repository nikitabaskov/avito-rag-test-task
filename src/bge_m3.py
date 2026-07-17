"""BGE-M3 hybrid retrieval (стретч, Фаза 10-improve).

bge-m3 отдаёт три представления одним прогоном: dense (bi-encoder), sparse
(lexical weights, как обучаемый BM25) и colbert (multi-vector, max-sim). Природа
сигнала разная — в отличие от e5 (скоррелировал с RoSBERTa) ошибки могут
декоррелировать, что даёт RRF реальный прирост.

Корпус 793, тело помещается в контекст bge-m3 (до 8192 tok) — chunking не нужен,
одно представление на статью (title + body_text).

Отдаём три матрицы скоров (nq × n_docs) под RRF: `bge_dense`, `bge_sparse`,
`bge_colbert`. Порядок article_ids совпадает с остальными ретриверами (по docs).
"""

from __future__ import annotations

import numpy as np

from .preprocess import ArticleDoc, preprocess_query


def _doc_text(d: ArticleDoc) -> str:
    return f"{d.title}. {d.body_text}".strip()


class BGEM3Retriever:
    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        revision: str | None = None,
        device: str | None = None,
        use_fp16: bool = True,
        batch_size: int = 8,
        doc_max_length: int = 4096,
        query_max_length: int = 256,
        use_colbert: bool = True,
    ):
        from FlagEmbedding import BGEM3FlagModel

        # FlagEmbedding.get_model зовёт snapshot_download БЕЗ revision, а **kwargs
        # до загрузки не доходят — пин через BGEM3FlagModel(revision=...) невозможен.
        # Поэтому качаем точный коммит сами и отдаём локальный путь: get_model видит
        # os.path.exists и грузит ровно эту ревизию (offline после первой загрузки).
        model_ref = model_name
        if revision:
            from huggingface_hub import snapshot_download

            model_ref = snapshot_download(repo_id=model_name, revision=revision)

        kw = {"use_fp16": use_fp16}
        if device:
            kw["devices"] = device
        self.model = BGEM3FlagModel(model_ref, **kw)
        self.batch_size = batch_size
        self.doc_max_length = doc_max_length
        self.query_max_length = query_max_length
        self.use_colbert = use_colbert
        self.article_ids: np.ndarray | None = None
        self._d_dense: np.ndarray | None = None            # (n, dim) L2-норм
        self._d_sparse: list[dict] | None = None           # lexical weights
        self._d_colbert: list[np.ndarray] | None = None    # (Ti, dim) на статью
        self._vocab: dict[int, int] | None = None          # token_id → колонка
        self._cache_q: list[str] | None = None             # мемоизация по батчу запросов
        self._cache: dict[str, np.ndarray] | None = None

    def _encode(self, texts: list[str], max_length: int) -> dict:
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            max_length=max_length,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=self.use_colbert,
        )

    def fit(self, docs: list[ArticleDoc]) -> "BGEM3Retriever":
        self.article_ids = np.array([d.article_id for d in docs])
        out = self._encode([_doc_text(d) for d in docs], self.doc_max_length)
        self._d_dense = np.asarray(out["dense_vecs"], dtype=np.float32)
        self._d_sparse = [
            {int(k): float(v) for k, v in w.items()} for w in out["lexical_weights"]
        ]
        # общий словарь по документам (токены запроса вне него дают 0 вклада)
        vocab: dict[int, int] = {}
        for w in self._d_sparse:
            for tid in w:
                vocab.setdefault(tid, len(vocab))
        self._vocab = vocab
        if self.use_colbert:
            self._d_colbert = [np.asarray(v, dtype=np.float32) for v in out["colbert_vecs"]]
        return self

    def _sparse_matrix(self, weights: list[dict], n_cols: int) -> np.ndarray:
        m = np.zeros((len(weights), n_cols), dtype=np.float32)
        for i, w in enumerate(weights):
            for tid, val in w.items():
                col = self._vocab.get(tid)
                if col is not None:
                    m[i, col] = val
        return m

    def _colbert_scores(self, q_colbert: list[np.ndarray]) -> np.ndarray:
        """(nq × n_docs): max-sim colbert. Векторизуем по токенам документов."""
        # склеиваем все токены документов + сегментные границы
        starts, cur = [], 0
        for v in self._d_colbert:
            starts.append(cur)
            cur += v.shape[0]
        all_d = np.concatenate(self._d_colbert, axis=0)          # (TotalTok, dim)
        starts = np.array(starts, dtype=np.int64)
        ends = np.append(starts[1:], all_d.shape[0])
        n_docs = len(self._d_colbert)
        out = np.empty((len(q_colbert), n_docs), dtype=np.float32)
        for qi, q in enumerate(q_colbert):                       # q: (Tq, dim)
            sims = q @ all_d.T                                   # (Tq, TotalTok)
            for dj in range(n_docs):
                block = sims[:, starts[dj] : ends[dj]]           # (Tq, Td)
                out[qi, dj] = block.max(axis=1).sum()            # Σ_t max_s
        return out

    def score_matrices(self, queries: list[str]) -> dict[str, np.ndarray]:
        # мемоизация: RRFFusion зовёт каждую ветку с одним и тем же батчем —
        # кодируем bge один раз на батч, а не трижды.
        if self._cache is not None and self._cache_q == queries:
            return self._cache
        mats = self._compute(queries)
        self._cache_q = list(queries)
        self._cache = mats
        return mats

    def _compute(self, queries: list[str]) -> dict[str, np.ndarray]:
        q = [preprocess_query(x) for x in queries]
        out = self._encode(q, self.query_max_length)
        q_dense = np.asarray(out["dense_vecs"], dtype=np.float32)
        q_sparse = [{int(k): float(v) for k, v in w.items()} for w in out["lexical_weights"]]

        mats: dict[str, np.ndarray] = {}
        mats["bge_dense"] = q_dense @ self._d_dense.T            # cosine (норм внутри)
        n_cols = len(self._vocab)
        qm = self._sparse_matrix(q_sparse, n_cols)
        dm = self._sparse_matrix(self._d_sparse, n_cols)
        mats["bge_sparse"] = qm @ dm.T
        if self.use_colbert:
            q_col = [np.asarray(v, dtype=np.float32) for v in out["colbert_vecs"]]
            mats["bge_colbert"] = self._colbert_scores(q_col)
        return mats


class BGEM3Branch:
    """Одна ветка bge-m3 (dense/sparse/colbert) как Retriever для RRFFusion.

    Все ветки делят один `BGEM3Retriever` — запросы кодируются один раз на батч
    (мемоизация в `score_matrices`).
    """

    def __init__(self, parent: BGEM3Retriever, key: str):
        self.parent = parent
        self.key = key
        self.article_ids = parent.article_ids

    def score_matrix(self, queries: list[str]) -> np.ndarray:
        return self.parent.score_matrices(queries)[self.key]


def build_bge_branches(parent: BGEM3Retriever) -> list[BGEM3Branch]:
    """Ветки bge для RRF: dense, sparse (+ colbert если включён)."""
    keys = ["bge_dense", "bge_sparse"]
    if parent.use_colbert:
        keys.append("bge_colbert")
    return [BGEM3Branch(parent, k) for k in keys]
