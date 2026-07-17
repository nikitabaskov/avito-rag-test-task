"""Error dashboard + бакеты промахов (TODO Фаза 7).

Запуск (нужен GPU/кэш dense-модели):
    HF_HUB_OFFLINE=1 uv run python -m src.error_analysis

Строит per-GT таблицу по calibration: для каждой правильной статьи — её ранг в
фьюжне и в каждом ретривере (bm25/char/dense), длина body, дубль-title. Пишет CSV
и печатает сводку по бакетам промахов (README §7.4):
- recall-потолок: GT вне топ-N кандидатов (никакой reranker не спасёт);
- ranking-loss: GT в кандидатах, но не в top-10;
- lexical-only / semantic-only: какая ветка нашла, а какая нет;
- длинные многотемные статьи; дубликаты title.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .data import load_articles, load_calibration
from .dense import DenseRetriever
from .fusion import RRFFusion, scores_to_ranks
from .lexical import BM25Retriever, CharTfidfRetriever
from .preprocess import build_article_docs

OUT = Path(__file__).resolve().parent.parent / "artifacts" / "error_dashboard.csv"


def main() -> None:
    cfg = load_config()
    articles = load_articles()
    cal = load_calibration()
    docs = build_article_docs(articles, cfg)
    queries = cal["query_text"].tolist()
    gts = cal["ground_truth"].tolist()
    qids = cal["query_id"].tolist()

    ids = np.array([d.article_id for d in docs])
    id2idx = {int(a): i for i, a in enumerate(ids)}
    title = {int(d.article_id): d.title for d in docs}
    body_len = {int(d.article_id): len(d.body_text) for d in docs}
    p95_len = np.percentile(list(body_len.values()), 95)
    title_counts = pd.Series([d.title for d in docs]).value_counts()

    lex = cfg["lexical"]; bm = lex["bm25"]; ct = lex["char_tfidf"]; d = cfg["dense"]; f = cfg["fusion"]
    bm25 = BM25Retriever(bm["k1"], bm["b"], bm["title_boost"]).fit(docs)
    char = CharTfidfRetriever(tuple(ct["ngram_range"]), ct["analyzer"]).fit(docs)
    dense = DenseRetriever(d["model_name"], d["model_revision"], d["query_prefix"],
                           d["passage_prefix"], d["batch_size"], device=d.get("device")).fit(docs)
    w = [f["weights"]["bm25"], f["weights"]["char_tfidf"], f["weights"]["dense"]]
    fusion = RRFFusion([bm25, char, dense], w, f["rrf_k"], f.get("rrf_cutoff"))

    M_bm = bm25.score_matrix(queries)
    M_ch = char.score_matrix(queries)
    M_de = dense.score_matrix(queries)
    M_fu = fusion.score_matrix(queries)
    R_bm = scores_to_ranks(M_bm); R_ch = scores_to_ranks(M_ch)
    R_de = scores_to_ranks(M_de); R_fu = scores_to_ranks(M_fu)

    fused_top10 = np.argsort(-M_fu, axis=1)[:, :10]

    rows = []
    for qi in range(len(queries)):
        top_titles = " | ".join(title[int(ids[j])] for j in fused_top10[qi][:5])
        for gt in gts[qi]:
            didx = id2idx[int(gt)]
            fr = int(R_fu[qi, didx])
            rows.append({
                "query_id": qids[qi],
                "query": queries[qi],
                "gt_id": int(gt),
                "gt_title": title[int(gt)],
                "fusion_rank": fr,
                "bm25_rank": int(R_bm[qi, didx]),
                "char_rank": int(R_ch[qi, didx]),
                "dense_rank": int(R_de[qi, didx]),
                "found@10": fr <= 10,
                "body_len": body_len[int(gt)],
                "long_article": body_len[int(gt)] > p95_len,
                "dup_title": title_counts[title[int(gt)]] > 1,
                "fusion_top5_titles": top_titles,
            })
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)

    # --- Сводка по бакетам ---
    total = len(df)
    found = df["found@10"].sum()
    miss = df[~df["found@10"]]
    top_n = f["top_n"]
    recall_ceiling = (miss["fusion_rank"] > top_n).sum()   # вне кандидатов
    ranking_loss = (miss["fusion_rank"] <= top_n).sum()    # в кандидатах, но не top-10
    dense_missed = ((miss[["bm25_rank", "char_rank"]].min(axis=1) <= 10) & (miss["dense_rank"] > 10)).sum()
    lexical_missed = ((miss["dense_rank"] <= 10) & (miss[["bm25_rank", "char_rank"]].min(axis=1) > 10)).sum()
    both_missed = ((miss["dense_rank"] > 10) & (miss[["bm25_rank", "char_rank"]].min(axis=1) > 10)).sum()

    print(f"CSV: {OUT}")
    print(f"\n=== Бакеты промахов (per-GT, всего GT-меток {total}) ===")
    print(f"found@10:            {found:4d} ({found/total:.1%})")
    print(f"miss@10:             {len(miss):4d} ({len(miss)/total:.1%})")
    print(f"  recall-потолок (вне top-{top_n} кандидатов): {recall_ceiling}  <- reranker/переранж не спасёт")
    print(f"  ranking-loss (в кандидатах, не top-10):     {ranking_loss}  <- цель для улучшения порядка")
    print(f"  из miss: dense промахнулся, лексика нашла:  {dense_missed}")
    print(f"  из miss: лексика промахнулась, dense нашёл: {lexical_missed}")
    print(f"  из miss: обе ветки промахнулись:            {both_missed}")
    print(f"  из miss: длинная статья (>p95={p95_len:.0f}): {miss['long_article'].sum()}")
    print(f"  из miss: дубль-title:                       {miss['dup_title'].sum()}")

    # мультилейбл: доля запросов где НЕ все GT в top-10
    per_q = df.groupby("query_id")["found@10"].agg(["sum", "count"])
    partial = ((per_q["sum"] < per_q["count"])).sum()
    print(f"\nЗапросов с неполным покрытием GT в top-10: {partial}/{len(per_q)}")


if __name__ == "__main__":
    main()
