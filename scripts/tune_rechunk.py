"""Ре-чанкинг: улучшает ли un-truncate dense-сигнал? (TODO Фаза 11, #8b probe).

Измерено (#8a): 384 слова → 12% пассажей >512 токенов, dense молча обрезает хвост;
длинные статьи перепредставлены в промахах (33/137). Гипотеза: меньший чанк убирает
обрезку → dense видит контент → hard-бакет (GT низко во всех ветках) сдвигается.

ДЕШЁВЫЙ пробник: только dense-only + fusion (текущие веса), БЕЗ CE (40 мин). Если
dense/fusion MAP растёт вне paired-CI → инвестируем в ре-тюнинг весов+λ+CE. Если
плоско → обрезка не вредила, закрываем #8b.

Запуск:  HF_HUB_OFFLINE=1 uv run python -m scripts.tune_rechunk --sizes 256 320 384
"""

from __future__ import annotations

import argparse
import copy
import time

import numpy as np

from src.config import load_config
from src.data import load_articles, load_calibration
from src.dense import DenseRetriever
from src.evaluate import _fmt_row, eval_retriever
from src.fusion import RRFFusion
from src.lexical import BM25Retriever, CharTfidfRetriever
from src.metrics import map_at_k_bootstrap_paired
from src.pipeline import rank_all
from src.preprocess import build_article_docs


def build_all(cfg, docs):
    lex = cfg["lexical"]; bm = lex["bm25"]; ct = lex["char_tfidf"]
    d = cfg["dense"]; f = cfg["fusion"]; wc = f["weights"]
    bm25 = BM25Retriever(bm["k1"], bm["b"], bm["title_boost"]).fit(docs)
    char = CharTfidfRetriever(tuple(ct["ngram_range"]), ct["analyzer"]).fit(docs)
    dense = DenseRetriever(d["model_name"], d["model_revision"], d["query_prefix"],
                           d["passage_prefix"], d["batch_size"], device=d.get("device")).fit(docs)
    fusion = RRFFusion([bm25, char, dense], [wc["bm25"], wc["char_tfidf"], wc["dense"]],
                       f["rrf_k"], f.get("rrf_cutoff"))
    return dense, fusion


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 320, 384])
    args = ap.parse_args()

    cfg = load_config(); seed = cfg.get("seed", 42)
    base_size = cfg["preprocess"].get("chunk_size_words", 384)
    a = load_articles(path=cfg["paths"].get("articles"))
    cal = load_calibration(path=cfg["paths"].get("calibration"))
    q = cal["query_text"].tolist(); g = cal["ground_truth"].tolist()

    # baseline (текущий размер) считаем первым — с ним paired-сравниваем
    sizes = sorted(set(args.sizes), reverse=True)
    results = {}
    dense_preds = {}
    fusion_preds = {}
    for size in sizes:
        c2 = copy.deepcopy(cfg)
        c2["preprocess"]["chunk_size_words"] = size
        t = time.time()
        docs = build_article_docs(a, c2)
        npass = sum(1 + len(d.chunks) for d in docs)
        dense, fusion = build_all(c2, docs)
        print(f"\n[size={size}] docs={len(docs)} пассажей={npass}  fit {time.time()-t:.0f}s")
        dm = eval_retriever(dense, q, g, seed)
        fm = eval_retriever(fusion, q, g, seed)
        print("  " + _fmt_row("dense-only", dm))
        print("  " + _fmt_row("fusion (тек.веса)", fm))
        results[size] = (dm, fm)
        dense_preds[size] = rank_all(dense, q, top_k=50)
        fusion_preds[size] = rank_all(fusion, q, top_k=50)

    # paired Δ против baseline (текущий chunk_size_words)
    if base_size in results:
        print(f"\n=== Paired Δ против baseline size={base_size} ===")
        for size in sizes:
            if size == base_size:
                continue
            for tag, preds in (("dense", dense_preds), ("fusion", fusion_preds)):
                dp, lo, hi = map_at_k_bootstrap_paired(preds[size], preds[base_size], g, 10, seed=seed)
                sig = "ЗНАЧИМ" if not (lo <= 0 <= hi) else "шум"
                print(f"  {tag:6s} size {size} vs {base_size}: Δ={dp:+.4f} [{lo:+.4f},{hi:+.4f}] {sig}")
    else:
        print(f"\n(baseline size={base_size} не в списке --sizes, paired-сравнение пропущено)")
    print("\nЕсли dense/fusion Δ значим и >0 → строим полный пайплайн (ре-тюнинг весов+λ+CE).")


if __name__ == "__main__":
    main()
