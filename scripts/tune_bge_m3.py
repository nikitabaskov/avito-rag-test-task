"""BGE-M3 hybrid в RRF (стретч, Фаза 10-improve).

Ветки: bm25, char, RoSBERTa (текущие) + bge_dense, bge_sparse, bge_colbert.
Random search весов/k/cutoff на train/dev. Сравнивает 3-ветки (baseline 0.503)
vs 6-веток. Отдельно печатает single-branch MAP каждой bge-ветки (декоррелируют ли).

Запуск: HF_HUB_OFFLINE=1 uv run python -m scripts.tune_bge_m3
"""

import time

import numpy as np

from src.bge_m3 import BGEM3Retriever
from src.config import load_config
from src.data import load_articles, load_calibration
from src.dense import DenseRetriever
from src.fusion import rrf_fuse
from src.lexical import BM25Retriever, CharTfidfRetriever
from src.metrics import map_at_k, map_at_k_bootstrap, mean_recall_at_k
from src.preprocess import build_article_docs


def main() -> None:
    cfg = load_config(); seed = cfg.get("seed", 42)
    a = load_articles(); cal = load_calibration()
    docs = build_article_docs(a, cfg)
    q = cal["query_text"].tolist(); g = cal["ground_truth"].tolist()
    ids = np.array([d.article_id for d in docs])

    lex = cfg["lexical"]; bm = lex["bm25"]; ct = lex["char_tfidf"]; d = cfg["dense"]
    t = time.time()
    bm25 = BM25Retriever(bm["k1"], bm["b"], bm["title_boost"]).fit(docs)
    char = CharTfidfRetriever(tuple(ct["ngram_range"]), ct["analyzer"]).fit(docs)
    ros = DenseRetriever(d["model_name"], d["model_revision"], d["query_prefix"],
                         d["passage_prefix"], d["batch_size"], device=d.get("device")).fit(docs)
    bge = BGEM3Retriever(device=d.get("device")).fit(docs)
    print("fit %.1fs" % (time.time() - t))

    t = time.time()
    bge_mats = bge.score_matrices(q)
    print("bge encode+score %.1fs" % (time.time() - t))

    names = ["bm25", "char", "ros", "bge_dense", "bge_sparse", "bge_colbert"]
    mats = [bm25.score_matrix(q), char.score_matrix(q), ros.score_matrix(q),
            bge_mats["bge_dense"], bge_mats["bge_sparse"], bge_mats["bge_colbert"]]

    def rank_from(fused, k):
        order = np.argsort(-fused, axis=1)[:, :k]
        return [[int(ids[i]) for i in row] for row in order]

    # single-branch MAP каждой ветки (сырой скор → top-10)
    print("\nsingle-branch MAP@10 (full-cal):")
    for i, nm in enumerate(names):
        m = map_at_k(rank_from(mats[i], 10), g, 10)
        print("  %-12s %.4f" % (nm, m))

    def map_on(sel, mats_sel, g_sel, w, k, cutoff):
        fused = rrf_fuse([mats_sel[i] for i in sel], w, k, cutoff)
        return map_at_k(rank_from(fused, 10), g_sel, 10)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(q)); n_dev = len(q) // 3
    dev, train = idx[:n_dev], idx[n_dev:]
    g_dev = [g[i] for i in dev]; g_train = [g[i] for i in train]
    mats_dev = [m[dev] for m in mats]; mats_train = [m[train] for m in mats]

    for sel, label in [([0, 1, 2], "3-ветки baseline (bm25+char+ros)"),
                       ([0, 1, 2, 3, 4, 5], "6-веток (+bge dense/sparse/colbert)"),
                       ([0, 1, 2, 3], "4-ветки (+bge_dense)"),
                       ([0, 1, 2, 4], "4-ветки (+bge_sparse)")]:
        nb = len(sel)
        best = None
        for _ in range(1000):
            w = list(rng.dirichlet([1] * nb) * nb)
            k = int(rng.choice([10, 20, 40, 60, 100]))
            cutoff = int(rng.choice([50, 100, 200, 793]))
            s = map_on(sel, mats_dev, g_dev, w, k, cutoff)
            if best is None or s > best[0]:
                best = (s, w, k, cutoff)
        tr = map_on(sel, mats_train, g_train, best[1], best[2], best[3])
        fused = rrf_fuse([mats[i] for i in sel], best[1], best[2], best[3])
        preds = rank_from(fused, 50)
        m, lo, hi = map_at_k_bootstrap(preds, g, 10, seed=seed)
        wstr = ", ".join("%s=%.2f" % (names[i], best[1][j]) for j, i in enumerate(sel))
        print("\n%s" % label)
        print("  dev=%.4f train-holdout=%.4f | k=%d cutoff=%d | %s"
              % (best[0], tr, best[2], best[3], wstr))
        print("  FULL-CAL MAP@10=%.4f [%.4f,%.4f] R@10=%.4f R@50=%.4f"
              % (m, lo, hi, mean_recall_at_k(preds, g, 10), mean_recall_at_k(preds, g, 50)))


if __name__ == "__main__":
    main()
