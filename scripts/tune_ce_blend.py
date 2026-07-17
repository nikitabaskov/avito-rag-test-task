"""CE-blend: мягкое смешение фьюжна и cross-encoder (Фаза 7, правка ranking-loss).

Жёсткий reranker (Фаза 6) топил со-релевантные. Здесь blended = (1-λ)·fusion + λ·CE
(min-max норм per-query). CE считаем ОДИН раз, λ перебираем дёшево.

Запуск: HF_HUB_OFFLINE=1 uv run python -m scripts.tune_ce_blend
"""

import time

import numpy as np

from src.config import load_config
from src.data import load_articles, load_calibration
from src.dense import DenseRetriever
from src.fusion import RRFFusion
from src.lexical import BM25Retriever, CharTfidfRetriever
from src.metrics import map_at_k_bootstrap, mean_recall_at_k
from src.preprocess import build_article_docs
from src.rerank import CrossEncoderReranker, ce_blend_predict, ce_materials


def main() -> None:
    cfg = load_config(); seed = cfg.get("seed", 42)
    a = load_articles(); cal = load_calibration()
    docs = build_article_docs(a, cfg)
    q = cal["query_text"].tolist(); g = cal["ground_truth"].tolist()
    ids = np.array([d.article_id for d in docs])

    lex = cfg["lexical"]; bm = lex["bm25"]; ct = lex["char_tfidf"]
    d = cfg["dense"]; f = cfg["fusion"]; rr = cfg["rerank"]
    t = time.time()
    bm25 = BM25Retriever(bm["k1"], bm["b"], bm["title_boost"]).fit(docs)
    char = CharTfidfRetriever(tuple(ct["ngram_range"]), ct["analyzer"]).fit(docs)
    dense = DenseRetriever(d["model_name"], d["model_revision"], d["query_prefix"],
                           d["passage_prefix"], d["batch_size"], device=d.get("device")).fit(docs)
    w = [f["weights"]["bm25"], f["weights"]["char_tfidf"], f["weights"]["dense"]]
    fusion = RRFFusion([bm25, char, dense], w, f["rrf_k"], f.get("rrf_cutoff"))
    ce = CrossEncoderReranker(rr["model_name"], rr.get("model_revision"),
                              batch_size=rr.get("batch_size", 64), device=d.get("device"))
    print("fit %.1fs" % (time.time() - t))

    top_n = f["top_n"]
    t = time.time()
    top_idx, fus_top, ce_top = ce_materials(fusion, dense, ce, q, top_n=top_n)
    print("CE inference %.1fs (N=%d)" % (time.time() - t, top_n))

    # train/dev для выбора λ
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(q)); n_dev = len(q) // 3
    dev, train = idx[:n_dev], idx[n_dev:]
    g_dev = [g[i] for i in dev]; g_train = [g[i] for i in train]

    from src.metrics import map_at_k

    def map_lam(sel, g_sel, lam):
        preds = ce_blend_predict(ids, top_idx[sel], fus_top[sel], ce_top[sel], lam, 10)
        return map_at_k(preds, g_sel, 10)

    print("\nλ   dev-MAP  train-holdout")
    best = None
    for lam in np.round(np.arange(0.0, 1.01, 0.1), 2):
        dv = map_lam(dev, g_dev, lam)
        tr = map_lam(train, g_train, lam)
        print("  %.1f  %.4f   %.4f" % (lam, dv, tr))
        if best is None or dv > best[0]:
            best = (dv, lam)

    lam = best[1]
    preds = ce_blend_predict(ids, top_idx, fus_top, ce_top, lam, 10)
    m, lo, hi = map_at_k_bootstrap(preds, g, 10, seed=seed)
    print("\nBEST λ=%.1f  FULL-CAL MAP@10=%.4f [%.4f,%.4f] R@10=%.4f"
          % (lam, m, lo, hi, mean_recall_at_k(preds, g, 10)))
    print("(λ=0.0 = чистый фьюжн для сравнения)")


if __name__ == "__main__":
    main()
