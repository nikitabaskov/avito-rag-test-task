"""Открытые лексические подходы: chunk-level BM25 + отдельные поля (TODO #8b хвост).

Тест гипотезы избыточности (вывод стадии A ре-чанкинга): улучшение отдельной ветки
не доходит до fusion, т.к. ветки скоррелированы в топе. Проверяем два открытых
подхода — оба CPU, без GPU-тюна (dense-матрица одна):

  A) chunk-level BM25: article_bm25 = title_w·title + MAX_chunk BM25(chunk)
     (вместо BM25 по телу целиком — убирает length-norm шум длинных статей).
  B) отдельное поле: title-only BM25 как 4-я ветка RRF.

Каждый вариант: ре-тюн весов RRF на OOF, paired Δ vs прод-fusion (0.5029). Значим >0
→ подход живой; шум → избыточность подтверждена (третий раз после dense).

Запуск:  HF_HUB_OFFLINE=1 uv run python -m scripts.tune_lexical_variants
"""

from __future__ import annotations

import time

import bm25s
import numpy as np

from src.config import load_config
from src.data import load_articles, load_calibration
from src.dense import DenseRetriever
from src.fusion import rrf_fuse
from src.lexical import BM25Retriever, CharTfidfRetriever
from src.metrics import map_at_k, map_at_k_bootstrap, map_at_k_bootstrap_paired
from src.preprocess import build_article_docs, lemmatize_text, preprocess_query


class ChunkBM25:
    """BM25 с max-агрегацией по чанкам (как dense max-over-passages, но лексика)."""

    def __init__(self, k1, b, title_weight):
        self.k1 = k1; self.b = b; self.tw = title_weight

    def fit(self, docs):
        self.article_ids = np.array([d.article_id for d in docs])
        self._n = len(docs)
        titles = [lemmatize_text(d.title).split() for d in docs]
        # плоский список чанков + границы статей
        chunk_tok = []; starts = []
        for d in docs:
            starts.append(len(chunk_tok))
            texts = [f"{c.heading or ''} {c.text}" for c in d.chunks] or [d.title]
            for t in texts:
                chunk_tok.append(lemmatize_text(t).split() or [""])
        self._starts = np.array(starts, dtype=np.int64)
        self._t = bm25s.BM25(k1=self.k1, b=self.b); self._t.index(titles, show_progress=False)
        self._c = bm25s.BM25(k1=self.k1, b=self.b); self._c.index(chunk_tok, show_progress=False)
        self._nchunks = len(chunk_tok)
        return self

    def _dense(self, bm, qtok, ncol):
        idx, sc = bm.retrieve(qtok, k=ncol, return_as="tuple", show_progress=False)
        out = np.zeros((len(qtok), ncol), dtype=np.float32)
        rows = np.arange(len(qtok))[:, None]; out[rows, idx] = sc
        return out

    def score_matrix(self, queries):
        qtok = [lemmatize_text(preprocess_query(q)).split() or [""] for q in queries]
        title = self._dense(self._t, qtok, self._n)
        chunk = self._dense(self._c, qtok, self._nchunks)
        chunk_max = np.maximum.reduceat(chunk, self._starts, axis=1)   # max по чанкам статьи
        return self.tw * title + chunk_max


class TitleBM25:
    """Только title-поле (для теста отдельного поля как ветки)."""

    def __init__(self, k1, b):
        self.k1 = k1; self.b = b

    def fit(self, docs):
        self.article_ids = np.array([d.article_id for d in docs])
        self._n = len(docs)
        self._t = bm25s.BM25(k1=self.k1, b=self.b)
        self._t.index([lemmatize_text(d.title).split() for d in docs], show_progress=False)
        return self

    def score_matrix(self, queries):
        qtok = [lemmatize_text(preprocess_query(q)).split() or [""] for q in queries]
        idx, sc = self._t.retrieve(qtok, k=self._n, return_as="tuple", show_progress=False)
        out = np.zeros((len(qtok), self._n), dtype=np.float32)
        rows = np.arange(len(qtok))[:, None]; out[rows, idx] = sc
        return out


def oof_fusion(mats, ids, g, cutoff, seed, n_search=400, nbranch=None):
    """5-fold OOF: на train ищем веса RRF (+k), применяем к held. Возвращает preds."""
    nq = len(g); nb = nbranch or len(mats)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(nq), 5)
    oof = [None] * nq
    for fi in range(5):
        test = folds[fi]; train = np.concatenate([folds[j] for j in range(5) if j != fi])
        g_tr = [g[i] for i in train]; Mtr = [m[train] for m in mats]
        best = None
        for _ in range(n_search):
            w = list(rng.dirichlet([1] * nb) * nb); k = int(rng.choice([10, 20, 40, 60]))
            fused = rrf_fuse(Mtr, w, k, cutoff)
            preds = [[int(ids[i]) for i in row] for row in np.argsort(-fused, axis=1)[:, :10]]
            s = map_at_k(preds, g_tr, 10)
            if best is None or s > best[0]:
                best = (s, w, k)
        Mte = [m[test] for m in mats]
        fused = rrf_fuse(Mte, best[1], best[2], cutoff)
        order = np.argsort(-fused, axis=1)[:, :10]
        for pos, i in enumerate(test):
            oof[i] = [int(ids[j]) for j in order[pos]]
    return oof


def main() -> None:
    cfg = load_config(); seed = cfg.get("seed", 42)
    f = cfg["fusion"]; cutoff = f.get("rrf_cutoff")
    cur_w = [f["weights"]["bm25"], f["weights"]["char_tfidf"], f["weights"]["dense"]]
    cur_k = f["rrf_k"]
    lex = cfg["lexical"]; bm = lex["bm25"]; ct = lex["char_tfidf"]; d = cfg["dense"]
    a = load_articles(path=cfg["paths"].get("articles"))
    cal = load_calibration(path=cfg["paths"].get("calibration"))
    q = cal["query_text"].tolist(); g = cal["ground_truth"].tolist()
    docs = build_article_docs(a, cfg)
    ids = np.array([dd.article_id for dd in docs])

    t = time.time()
    bm25 = BM25Retriever(bm["k1"], bm["b"], bm["title_boost"]).fit(docs)
    char = CharTfidfRetriever(tuple(ct["ngram_range"]), ct["analyzer"]).fit(docs)
    dense = DenseRetriever(d["model_name"], d["model_revision"], d["query_prefix"],
                           d["passage_prefix"], d["batch_size"], device=d.get("device")).fit(docs)
    chunk = ChunkBM25(bm["k1"], bm["b"], bm["title_boost"]).fit(docs)
    title = TitleBM25(bm["k1"], bm["b"]).fit(docs)
    print("fit %.0fs" % (time.time() - t))

    M_bm = bm25.score_matrix(q); M_ch = char.score_matrix(q); M_de = dense.score_matrix(q)
    M_ck = chunk.score_matrix(q); M_ti = title.score_matrix(q)

    def preds_of(mats, w, k):
        fused = rrf_fuse(mats, w, k, cutoff)
        return [[int(ids[i]) for i in row] for row in np.argsort(-fused, axis=1)[:, :10]]

    base_preds = preds_of([M_bm, M_ch, M_de], cur_w, cur_k)   # прод fusion

    def rep(name, preds):
        m, lo, hi = map_at_k_bootstrap(preds, g, 10, seed=seed)
        print(f"  {name:34s} MAP@10 = {m:.4f} [{lo:.4f}, {hi:.4f}]")
        return m

    def verdict(preds):
        dp, lo, hi = map_at_k_bootstrap_paired(preds, base_preds, g, 10, seed=seed)
        sig = "ЗНАЧИМ" if (dp > 0 and not lo <= 0 <= hi) else "шум"
        return f"paired Δ = {dp:+.4f} [{lo:+.4f}, {hi:+.4f}] → {sig}"

    print("\n=== Лексические варианты (OOF ре-тюн весов) vs прод-fusion ===")
    rep("прод-fusion (bm25+char+dense)", base_preds)

    print("\nA) chunk-BM25 вместо body-BM25:")
    a_oof = oof_fusion([M_ck, M_ch, M_de], ids, g, cutoff, seed)
    rep("  chunkBM25+char+dense (OOF)", a_oof)
    print("  " + verdict(a_oof))

    print("\nB) +title-only BM25 (4-я ветка):")
    b_oof = oof_fusion([M_bm, M_ch, M_de, M_ti], ids, g, cutoff, seed, nbranch=4)
    rep("  bm25+char+dense+title (OOF)", b_oof)
    print("  " + verdict(b_oof))

    print("\nЗначим >0 → подход живой; шум → избыточность (веток) подтверждена.")


if __name__ == "__main__":
    main()
