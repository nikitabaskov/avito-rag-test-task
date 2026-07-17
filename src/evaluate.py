"""Оценка на calibration: MAP@10 / Recall@10 / Recall@50 + ablation + тюнинг.

Запуск: `uv run python -m src.evaluate`

Фаза 3 — первый чекпоинт метрики. Считаем лексические ветки по отдельности
(BM25, char-TFIDF) с bootstrap CI, тюним BM25 (`k1`, `b`, вес title) на train/dev
сплите (не на всех 500 сразу — защита от переобучения).
"""

from __future__ import annotations

import argparse

import numpy as np

from .config import load_config
from .data import load_articles, load_calibration
from .lexical import BM25Retriever, CharTfidfRetriever
from .metrics import map_at_k_bootstrap, mean_recall_at_k
from .pipeline import rank_all
from .preprocess import build_article_docs


def eval_retriever(
    retriever, queries: list[str], gts: list[list[int]], seed: int = 42
) -> dict[str, float]:
    preds = rank_all(retriever, queries, top_k=50)
    map10, lo, hi = map_at_k_bootstrap(preds, gts, k=10, seed=seed)
    return {
        "MAP@10": map10,
        "ci_lo": lo,
        "ci_hi": hi,
        "Recall@10": mean_recall_at_k(preds, gts, k=10),
        "Recall@50": mean_recall_at_k(preds, gts, k=50),
    }


def _fmt_row(name: str, m: dict[str, float]) -> str:
    return (
        f"{name:<22} MAP@10={m['MAP@10']:.4f} "
        f"[{m['ci_lo']:.4f}, {m['ci_hi']:.4f}]  "
        f"R@10={m['Recall@10']:.4f}  R@50={m['Recall@50']:.4f}"
    )


def tune_bm25(
    docs, queries: list[str], gts: list[list[int]], seed: int = 42
) -> dict:
    """Грид по k1/b/title_weight на train/dev сплите. Возвращает лучший конфиг."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(queries))
    n_dev = len(queries) // 3
    dev_i, train_i = idx[:n_dev], idx[n_dev:]  # train не используется для fit
    # BM25 без обучения параметров; «train» тут не нужен для fit, тюним по dev,
    # финальную оценку даём на train как hold-out проверку переноса.
    dev_q = [queries[i] for i in dev_i]
    dev_g = [gts[i] for i in dev_i]
    train_q = [queries[i] for i in train_i]
    train_g = [gts[i] for i in train_i]

    grid_k1 = [0.9, 1.2, 1.5, 1.8]
    grid_b = [0.4, 0.6, 0.75, 0.9]
    grid_tw = [1.0, 2.0, 3.0, 4.0]

    best = None
    for k1 in grid_k1:
        for b in grid_b:
            for tw in grid_tw:
                r = BM25Retriever(k1=k1, b=b, title_weight=tw).fit(docs)
                preds = rank_all(r, dev_q, top_k=10)
                from .metrics import map_at_k

                score = map_at_k(preds, dev_g, k=10)
                if best is None or score > best["dev_map"]:
                    best = {"k1": k1, "b": b, "title_weight": tw, "dev_map": score}

    # проверка переноса на train (hold-out)
    r = BM25Retriever(**{k: best[k] for k in ("k1", "b", "title_weight")}).fit(docs)
    preds = rank_all(r, train_q, top_k=10)
    from .metrics import map_at_k

    best["train_map"] = map_at_k(preds, train_g, k=10)
    return best


_UNSET = object()


def build_dense(cfg, docs, model_name=None, prefixes=None, revision=_UNSET):
    from .dense import DenseRetriever

    d = cfg["dense"]
    # Дефолтная модель — берём её пин из конфига. Override без явной revision →
    # None (пин RoSBERTa не относится к e5, иначе фейл загрузки, баг #3).
    if revision is _UNSET:
        revision = d.get("model_revision") if model_name is None else None
    return DenseRetriever(
        model_name or d["model_name"], revision,
        (prefixes or (d["query_prefix"], d["passage_prefix"]))[0],
        (prefixes or (d["query_prefix"], d["passage_prefix"]))[1],
        d.get("batch_size", 32), device=d.get("device"),
    ).fit(docs)


def eval_dense_and_fusion(docs, queries, gts, cfg, seed, bm25, char) -> None:
    """Dense-ablation (README §6.1) + RRF-фьюжн. Требует загрузку весов."""
    from .fusion import RRFFusion

    d = cfg["dense"]
    models = d.get("candidates", [{"model_name": d["model_name"],
        "query_prefix": d["query_prefix"], "passage_prefix": d["passage_prefix"]}])
    print("\n=== Dense-only ablation (Фаза 4) ===")
    primary = None
    for m in models:
        r = build_dense(cfg, docs, m["model_name"],
                        (m.get("query_prefix", "query: "), m.get("passage_prefix", "passage: ")),
                        revision=m.get("model_revision"))
        if m["model_name"] == d["model_name"]:
            primary = r
        print(_fmt_row(f"dense {m['model_name'].split('/')[-1]}",
                       eval_retriever(r, queries, gts, seed)))
    if primary is None:
        primary = build_dense(cfg, docs)

    f = cfg["fusion"]
    w = [f["weights"]["bm25"], f["weights"]["char_tfidf"], f["weights"]["dense"]]
    fusion = RRFFusion([bm25, char, primary], w, f["rrf_k"], f.get("rrf_cutoff"))
    print("\n=== RRF-фьюжн (Фаза 5) ===")
    print(_fmt_row("RRF bm25+char+dense", eval_retriever(fusion, queries, gts, seed)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", action="store_true", help="прогнать dense-модели (качает веса)")
    args = parser.parse_args()

    cfg = load_config()
    seed = cfg.get("seed", 42)
    articles = load_articles()
    cal = load_calibration()
    queries = cal["query_text"].tolist()
    gts = cal["ground_truth"].tolist()

    print("Строю документы (HTML-очистка + лемматизация)...")
    docs = build_article_docs(articles, cfg)
    print(f"docs={len(docs)}, queries={len(queries)}\n")

    lex = cfg["lexical"]
    bm = lex["bm25"]
    bm25 = BM25Retriever(
        k1=bm["k1"], b=bm["b"], title_weight=bm["title_boost"]
    ).fit(docs)
    ct = lex["char_tfidf"]
    chartfidf = CharTfidfRetriever(
        ngram_range=tuple(ct["ngram_range"]), analyzer=ct["analyzer"]
    ).fit(docs)

    print("=== Ablation (Фаза 3, лексический baseline) ===")
    print(_fmt_row("BM25 (default cfg)", eval_retriever(bm25, queries, gts, seed)))
    print(_fmt_row("char-TFIDF", eval_retriever(chartfidf, queries, gts, seed)))

    print("\n=== Тюнинг BM25 (train/dev split) ===")
    best = tune_bm25(docs, queries, gts, seed)
    print(
        f"best: k1={best['k1']} b={best['b']} title_weight={best['title_weight']} "
        f"| dev MAP@10={best['dev_map']:.4f} | train(hold-out) MAP@10={best['train_map']:.4f}"
    )
    tuned = BM25Retriever(
        k1=best["k1"], b=best["b"], title_weight=best["title_weight"]
    ).fit(docs)
    print(_fmt_row("BM25 (tuned, full cal)", eval_retriever(tuned, queries, gts, seed)))

    if args.dense:
        eval_dense_and_fusion(docs, queries, gts, cfg, seed, bm25, chartfidf)


if __name__ == "__main__":
    main()
