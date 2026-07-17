"""LTR фичи из веток + CE (TODO Фаза 11, learning-to-rank).

Строит `artifacts/ltr_features.npz` для оффлайн-OOF-оценки (`scripts/tune_ltr_oof.py`).
Фич-спека — единая с прод-путём: `src.ltr.ltr_features` (18 фич на пару query×candidate,
БЕЗ article_id — утечка перекоса GT). Здесь добавляем только метку y=∈GT и группировку.

CE берём из кеша artifacts/ce_prod_cal.npz (см. error_analysis_paired), иначе считаем.

Запуск:  HF_HUB_OFFLINE=1 uv run python -m scripts.build_ltr_features
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import load_config
from src.data import load_articles, load_calibration
from src.ltr import FEAT_NAMES, ltr_features
from src.predict import build_fusion
from src.preprocess import build_article_docs

CE_CACHE = Path(__file__).resolve().parent.parent / "artifacts" / "ce_prod_cal.npz"
OUT = Path(__file__).resolve().parent.parent / "artifacts" / "ltr_features.npz"


def main() -> None:
    cfg = load_config()
    a = load_articles(path=cfg["paths"].get("articles"))
    cal = load_calibration(path=cfg["paths"].get("calibration"))
    docs = build_article_docs(a, cfg)
    q = cal["query_text"].tolist()
    g = cal["ground_truth"].tolist()
    qids = np.array(cal["query_id"].tolist())
    nq = len(q)
    top_n = int(cfg["fusion"]["top_n"])

    fusion, dense = build_fusion(cfg, docs)
    fused = fusion.score_matrix(q)
    top_idx = np.argsort(-fused, axis=1)[:, :top_n]             # (nq, top_n)

    # CE из кеша (top_idx детерминирован — должен совпасть) либо считаем
    if CE_CACHE.exists() and np.load(CE_CACHE)["top_idx"].shape == top_idx.shape \
            and np.array_equal(np.load(CE_CACHE)["top_idx"], top_idx):
        ce_top = np.load(CE_CACHE)["ce_top"]
        print(f"CE из кеша {CE_CACHE}")
    else:
        from src.rerank import CrossEncoderReranker, ce_materials
        ce = CrossEncoderReranker(
            cfg["rerank"]["model_name"], cfg["rerank"].get("model_revision"),
            batch_size=cfg["rerank"].get("batch_size", 64),
            device=cfg["dense"].get("device"),
        )
        _, _, ce_top = ce_materials(fusion, dense, ce, q, top_n=top_n)
        print("CE посчитан (кеш не подошёл)")

    # единая фич-спека с прод-путём
    X, row_aid = ltr_features(fusion, dense, docs, q, top_idx, ce_top)
    row_qidx = (np.arange(nq * top_n) // top_n).astype(np.int32)
    gt = [set(int(x) for x in g[qi]) for qi in range(nq)]
    y = np.array(
        [1 if int(row_aid[r]) in gt[row_qidx[r]] else 0 for r in range(nq * top_n)],
        dtype=np.int32,
    )

    OUT.parent.mkdir(exist_ok=True)
    np.savez(
        OUT, X=X, y=y, row_qidx=row_qidx, row_aid=row_aid,
        qids=qids, top_n=top_n, feat_names=np.array(FEAT_NAMES),
    )
    pos = int(y.sum())
    print(f"→ {OUT}")
    print(f"строк={len(y)} (nq={nq}×top_n={top_n}), позитивов={pos} ({pos/len(y):.2%}), фич={len(FEAT_NAMES)}")
    per_q_pos = y.reshape(nq, top_n).sum(axis=1)
    total_gt = sum(len(set(x)) for x in g)
    print(f"GT в кандидатах: {int(per_q_pos.sum())}/{total_gt} "
          f"({per_q_pos.sum()/total_gt:.1%}) — потолок recall LTR")


if __name__ == "__main__":
    main()
