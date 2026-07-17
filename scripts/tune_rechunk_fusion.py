"""Ре-чанкинг стадия A: доходит ли dense-прирост до fusion? (TODO #8b).

Пробник tune_rechunk показал: меньший чанк значимо поднимает dense-only (320: +0.0165
paired), но fusion с ТЕКУЩИМИ весами плоский — веса тюнились под старый dense. Здесь
ЧЕСТНО ре-тюним RRF-веса на OOF при новом размере и paired-сравниваем с прод-fusion.

Если OOF-fusion@S значимо > прод-fusion (0.5029) → dense-прирост доходит до топа →
стадия B (CE@S + сабмит). Если плоско → лексика перекрывает dense-гейн на уровне
fusion → тупик для MAP.

Матрицы веток кешируются в artifacts/rechunk_S{size}.npz (для стадии B без ре-encode).

Запуск:  HF_HUB_OFFLINE=1 uv run python -m scripts.tune_rechunk_fusion --size 320
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np

from src.config import load_config
from src.data import load_articles, load_calibration
from src.dense import DenseRetriever
from src.fusion import rrf_fuse
from src.lexical import BM25Retriever, CharTfidfRetriever
from src.metrics import map_at_k, map_at_k_bootstrap, map_at_k_bootstrap_paired
from src.preprocess import build_article_docs

ART = Path(__file__).resolve().parent.parent / "artifacts"


def branch_mats(cfg, size, a, q):
    c2 = copy.deepcopy(cfg); c2["preprocess"]["chunk_size_words"] = size
    docs = build_article_docs(a, c2)
    ids = np.array([d.article_id for d in docs])
    lex = cfg["lexical"]; bm = lex["bm25"]; ct = lex["char_tfidf"]; d = cfg["dense"]
    bm25 = BM25Retriever(bm["k1"], bm["b"], bm["title_boost"]).fit(docs)
    char = CharTfidfRetriever(tuple(ct["ngram_range"]), ct["analyzer"]).fit(docs)
    dense = DenseRetriever(d["model_name"], d["model_revision"], d["query_prefix"],
                           d["passage_prefix"], d["batch_size"], device=d.get("device")).fit(docs)
    return [bm25.score_matrix(q), char.score_matrix(q), dense.score_matrix(q)], ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--n-search", type=int, default=400)
    args = ap.parse_args()

    cfg = load_config(); seed = cfg.get("seed", 42)
    base_size = cfg["preprocess"].get("chunk_size_words", 384)
    f = cfg["fusion"]; cutoff = f.get("rrf_cutoff")
    cur_w = [f["weights"]["bm25"], f["weights"]["char_tfidf"], f["weights"]["dense"]]
    cur_k = f["rrf_k"]
    a = load_articles(path=cfg["paths"].get("articles"))
    cal = load_calibration(path=cfg["paths"].get("calibration"))
    q = cal["query_text"].tolist(); g = cal["ground_truth"].tolist()
    nq = len(q)

    t = time.time()
    M_base, ids = branch_mats(cfg, base_size, a, q)
    M_s, _ = branch_mats(cfg, args.size, a, q)
    print("fit обоих размеров %.0fs" % (time.time() - t))
    np.savez(ART / f"rechunk_S{args.size}.npz",
             bm25=M_s[0], char=M_s[1], dense=M_s[2], ids=ids)

    def preds_of(mats, w, k):
        fused = rrf_fuse(mats, w, k, cutoff)
        order = np.argsort(-fused, axis=1)[:, :10]
        return [[int(ids[i]) for i in row] for row in order]

    # baseline = прод fusion (текущие веса на 384)
    base_preds = preds_of(M_base, cur_w, cur_k)

    # OOF ре-тюнинг весов при size=S
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(nq), 5)
    oof = [None] * nq
    for fi in range(5):
        test = folds[fi]; train = np.concatenate([folds[j] for j in range(5) if j != fi])
        g_tr = [g[i] for i in train]
        Mtr = [m[train] for m in M_s]
        best = None
        for _ in range(args.n_search):
            w = list(rng.dirichlet([1, 1, 1]) * 3)
            k = int(rng.choice([10, 20, 40, 60]))
            fused = rrf_fuse(Mtr, w, k, cutoff)
            order = np.argsort(-fused, axis=1)[:, :10]
            preds = [[int(ids[i]) for i in row] for row in order]
            s = map_at_k(preds, g_tr, 10)
            if best is None or s > best[0]:
                best = (s, w, k)
        Mte = [m[test] for m in M_s]
        fused = rrf_fuse(Mte, best[1], best[2], cutoff)
        order = np.argsort(-fused, axis=1)[:, :10]
        for pos, i in enumerate(test):
            oof[i] = [int(ids[j]) for j in order[pos]]

    def rep(name, preds):
        m, lo, hi = map_at_k_bootstrap(preds, g, 10, seed=seed)
        print(f"  {name:28s} MAP@10 = {m:.4f} [{lo:.4f}, {hi:.4f}]")
        return m

    print(f"\n=== Стадия A: fusion @size={args.size} (OOF ре-тюн весов) vs прод @{base_size} ===")
    mb = rep(f"прод-fusion @{base_size} (тек.веса)", base_preds)
    ms = rep(f"OOF-fusion @{args.size} (ре-тюн)", oof)
    dp, lo, hi = map_at_k_bootstrap_paired(oof, base_preds, g, 10, seed=seed)
    sig = "ЗНАЧИМ → стадия B (CE@S)" if (dp > 0 and not lo <= 0 <= hi) else "шум → тупик для MAP"
    print(f"\n  paired Δ = {dp:+.4f} [{lo:+.4f}, {hi:+.4f}] → {sig}")
    print(f"  матрицы веток @{args.size} закешированы → artifacts/rechunk_S{args.size}.npz")


if __name__ == "__main__":
    main()
