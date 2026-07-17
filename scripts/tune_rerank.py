"""Сравнение reranker-кандидатов (Фаза 6): модель × N кандидатов.

Запуск (офлайн, из кэша HF):
    HF_HUB_OFFLINE=1 uv run python -m scripts.tune_rerank

Выводит baseline фьюжна (без reranker) и MAP@10/R@10 с bootstrap CI для каждой
reranker-модели при N ∈ {50, 100}. Выбранную модель/N пишем в configs/default.yaml.
"""

import time

from src.config import load_config
from src.data import load_articles, load_calibration
from src.dense import DenseRetriever
from src.fusion import RRFFusion
from src.lexical import BM25Retriever, CharTfidfRetriever
from src.metrics import map_at_k_bootstrap, mean_recall_at_k
from src.pipeline import rank_all
from src.preprocess import build_article_docs
from src.rerank import CrossEncoderReranker, rerank_predict


def main() -> None:
    cfg = load_config()
    seed = cfg.get("seed", 42)
    articles = load_articles()
    cal = load_calibration()
    docs = build_article_docs(articles, cfg)
    q = cal["query_text"].tolist()
    g = cal["ground_truth"].tolist()

    lex = cfg["lexical"]; bm = lex["bm25"]; ct = lex["char_tfidf"]
    d = cfg["dense"]; f = cfg["fusion"]
    t = time.time()
    bm25 = BM25Retriever(bm["k1"], bm["b"], bm["title_boost"]).fit(docs)
    char = CharTfidfRetriever(tuple(ct["ngram_range"]), ct["analyzer"]).fit(docs)
    dense = DenseRetriever(
        d["model_name"], d["model_revision"], d["query_prefix"],
        d["passage_prefix"], d["batch_size"], device=d.get("device"),
    ).fit(docs)
    w = [f["weights"]["bm25"], f["weights"]["char_tfidf"], f["weights"]["dense"]]
    fusion = RRFFusion([bm25, char, dense], w, f["rrf_k"], f.get("rrf_cutoff"))
    print("fit %.1fs" % (time.time() - t))

    fp = rank_all(fusion, q, 50)
    m, lo, hi = map_at_k_bootstrap(fp, g, 10, seed=seed)
    print("NO-RERANK fusion MAP@10=%.4f [%.4f,%.4f] R@10=%.4f"
          % (m, lo, hi, mean_recall_at_k(fp, g, 10)))

    candidates = cfg["rerank"].get(
        "candidates", [{"model_name": cfg["rerank"]["model_name"]}]
    )
    for c in candidates:
        name = c["model_name"]
        t = time.time()
        ce = CrossEncoderReranker(
            name, c.get("revision"), batch_size=cfg["rerank"].get("batch_size", 64),
            device=d.get("device"), max_length=c.get("max_length", 512),
        )
        print("load %s %.1fs" % (name.split("/")[-1], time.time() - t))
        for n in cfg["rerank"].get("tune_top_n", [50, 100]):
            t = time.time()
            preds = rerank_predict(fusion, dense, ce, q, top_n=n, final_k=10)
            m, lo, hi = map_at_k_bootstrap(preds, g, 10, seed=seed)
            print("  %-32s N=%3d MAP@10=%.4f [%.4f,%.4f] R@10=%.4f (%.1fs)"
                  % (name.split("/")[-1], n, m, lo, hi,
                     mean_recall_at_k(preds, g, 10), time.time() - t))


if __name__ == "__main__":
    main()
