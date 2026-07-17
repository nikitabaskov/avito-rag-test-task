"""LTR фичи из веток + CE (TODO Фаза 11, learning-to-rank).

Для каждого запроса берём top_n кандидатов ПРОД-фьюжна и строим фичи-вектор на
пару (запрос, кандидат): скоры/ранги каждой ветки, dense max/2nd/gap, CE-скор,
title-overlap, длина запроса, разброс рангов веток. Метка = 1 если кандидат ∈ GT.

БЕЗ `article_id`/популярности (утечка перекоса GT — запрещено заданием).

CE берём из кеша artifacts/ce_prod_cal.npz (см. error_analysis_paired), иначе
считаем. Результат → artifacts/ltr_features.npz (потребляет tune_ltr_oof.py, оффлайн).

Запуск:  HF_HUB_OFFLINE=1 uv run python -m scripts.build_ltr_features
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from src.config import load_config
from src.data import load_articles, load_calibration
from src.fusion import scores_to_ranks
from src.predict import build_fusion
from src.preprocess import build_article_docs, preprocess_query

CE_CACHE = Path(__file__).resolve().parent.parent / "artifacts" / "ce_prod_cal.npz"
OUT = Path(__file__).resolve().parent.parent / "artifacts" / "ltr_features.npz"
_WORD = re.compile(r"[а-яёa-z0-9]+", re.I)


def _toks(s: str) -> set[str]:
    return set(_WORD.findall((s or "").lower()))


def main() -> None:
    cfg = load_config()
    a = load_articles(path=cfg["paths"].get("articles"))
    cal = load_calibration(path=cfg["paths"].get("calibration"))
    docs = build_article_docs(a, cfg)
    q = cal["query_text"].tolist(); g = cal["ground_truth"].tolist()
    qids = np.array(cal["query_id"].tolist())
    ids = np.array([d.article_id for d in docs])
    title_tok = {i: _toks(d.title) for i, d in enumerate(docs)}
    nq = len(q)

    f = cfg["fusion"]; rr = cfg["rerank"]; d = cfg["dense"]; top_n = f["top_n"]
    fusion, dense = build_fusion(cfg, docs)

    # ветки: порядок build_fusion = [bm25, char, dense] (+ bge если enabled; здесь нет)
    M = [r.score_matrix(q) for r in fusion.retrievers]
    R = [scores_to_ranks(m) for m in M]
    fused = fusion.score_matrix(q)
    R_fu = scores_to_ranks(fused)
    top_idx = np.argsort(-fused, axis=1)[:, :top_n]              # (nq, top_n)

    dtop = dense.passage_topk_scores(q, k=2)                     # (nq, ndocs, 2)

    # CE из кеша (top_idx детерминирован — должен совпасть) либо считаем
    if CE_CACHE.exists() and np.load(CE_CACHE)["top_idx"].shape == top_idx.shape \
            and np.array_equal(np.load(CE_CACHE)["top_idx"], top_idx):
        ce_top = np.load(CE_CACHE)["ce_top"]
        print(f"CE из кеша {CE_CACHE}")
    else:
        from src.rerank import CrossEncoderReranker, ce_materials
        ce = CrossEncoderReranker(rr["model_name"], rr.get("model_revision"),
                                  batch_size=rr.get("batch_size", 64), device=d.get("device"))
        _, _, ce_top = ce_materials(fusion, dense, ce, q, top_n=top_n)
        print("CE посчитан (кеш не подошёл)")

    qtok = [_toks(x) for x in q]
    qlen_c = np.array([len(x) for x in q], dtype=np.float32)
    qlen_w = np.array([len(_WORD.findall(x)) for x in q], dtype=np.float32)

    feat_names = [
        "rrf_score", "rrf_rank", "cand_pos",
        "bm25_score", "bm25_rank", "char_score", "char_rank",
        "dense_max", "dense_2nd", "dense_gap", "dense_rank",
        "ce_score", "title_overlap",
        "branch_rank_min", "branch_rank_max", "branch_rank_spread",
        "query_nchars", "query_nwords",
    ]
    F = len(feat_names)
    X = np.zeros((nq * top_n, F), dtype=np.float32)
    y = np.zeros(nq * top_n, dtype=np.int32)
    row_qidx = np.zeros(nq * top_n, dtype=np.int32)
    row_aid = np.zeros(nq * top_n, dtype=np.int64)

    r = 0
    for qi in range(nq):
        gt = set(int(x) for x in g[qi])
        qt = qtok[qi]
        for j in range(top_n):
            didx = int(top_idx[qi, j])
            br = [int(R[b][qi, didx]) for b in range(len(R))]     # ранги веток
            dmax = float(dtop[qi, didx, 0])
            d2 = dtop[qi, didx, 1]
            d2 = float(d2) if np.isfinite(d2) else dmax
            ov = (len(qt & title_tok[didx]) / len(qt | title_tok[didx])) if qt else 0.0
            X[r] = [
                float(fused[qi, didx]), float(R_fu[qi, didx]), float(j),
                float(M[0][qi, didx]), float(br[0]),
                float(M[1][qi, didx]), float(br[1]),
                dmax, d2, dmax - d2, float(br[2]),
                float(ce_top[qi, j]), ov,
                float(min(br)), float(max(br)), float(max(br) - min(br)),
                qlen_c[qi], qlen_w[qi],
            ]
            y[r] = 1 if int(ids[didx]) in gt else 0
            row_qidx[r] = qi
            row_aid[r] = int(ids[didx])
            r += 1

    OUT.parent.mkdir(exist_ok=True)
    np.savez(
        OUT, X=X, y=y, row_qidx=row_qidx, row_aid=row_aid,
        qids=qids, top_n=top_n, feat_names=np.array(feat_names),
    )
    pos = int(y.sum())
    print(f"→ {OUT}")
    print(f"строк={len(y)} (nq={nq}×top_n={top_n}), позитивов={pos} ({pos/len(y):.2%}), фич={F}")
    # сколько GT попало в кандидаты (потолок LTR)
    per_q_pos = y.reshape(nq, top_n).sum(axis=1)
    total_gt = sum(len(set(x)) for x in g)
    print(f"GT в кандидатах: {int(per_q_pos.sum())}/{total_gt} "
          f"({per_q_pos.sum()/total_gt:.1%}) — потолок recall LTR")


if __name__ == "__main__":
    main()
