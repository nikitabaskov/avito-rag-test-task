"""Paired error analysis ПО ЗАПРОСАМ (TODO Фаза 11, диагностика перед LTR).

Ревью: MAP усредняет по запросам, а прошлый дашборд бакетил по GT-меткам — 4
промаха одного запроса визуально доминируют над 4 разными. Здесь единица анализа
= запрос: per-query AP@10 под ПРОД-пайплайном (CE-blend, λ из конфига), бакеты по
AP и по |GT|, характеристика провалов.

Вопрос, на который отвечаем: систематика в ranking-loss есть (→ LTR оправдан) или
шум близких дублей/мультилейбл-хвоста (→ пайплайн насыщен, 0.5455 потолок)?

CE считается один раз и кешируется в artifacts/ce_prod_cal.npz — повторный запуск
анализа мгновенный. `--fusion-only` — быстрый превью без GPU/CE (оценивает сырой
фьюжн, не прод).

Запуск:
    HF_HUB_OFFLINE=1 uv run python -m scripts.error_analysis_paired            # прод (CE)
    HF_HUB_OFFLINE=1 uv run python -m scripts.error_analysis_paired --fusion-only
    HF_HUB_OFFLINE=1 uv run python -m scripts.error_analysis_paired --refresh-ce
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.data import load_articles, load_calibration
from src.metrics import ap_at_k
from src.predict import build_fusion
from src.preprocess import build_article_docs

CACHE = Path(__file__).resolve().parent.parent / "artifacts" / "ce_prod_cal.npz"
OUT = Path(__file__).resolve().parent.parent / "artifacts" / "error_paired.csv"
_WORD = re.compile(r"[а-яёa-z0-9]+", re.I)


def _toks(s: str) -> set[str]:
    return set(_WORD.findall((s or "").lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _minmax(x: np.ndarray) -> np.ndarray:
    lo = x.min(axis=1, keepdims=True); hi = x.max(axis=1, keepdims=True)
    return (x - lo) / np.clip(hi - lo, 1e-9, None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fusion-only", action="store_true", help="без CE (быстро, не прод)")
    ap.add_argument("--refresh-ce", action="store_true", help="пересчитать CE-кеш")
    args = ap.parse_args()

    cfg = load_config(); seed = cfg.get("seed", 42)
    a = load_articles(path=cfg["paths"].get("articles"))
    cal = load_calibration(path=cfg["paths"].get("calibration"))
    docs = build_article_docs(a, cfg)
    q = cal["query_text"].tolist(); g = cal["ground_truth"].tolist()
    qids = cal["query_id"].tolist()
    ids = np.array([d.article_id for d in docs])
    id2idx = {int(x): i for i, x in enumerate(ids)}
    title = {int(d.article_id): d.title for d in docs}
    gt_tok = {int(d.article_id): _toks(d.title) for d in docs}
    nq = len(q)

    f = cfg["fusion"]; rr = cfg["rerank"]; top_n = f["top_n"]
    fusion, dense = build_fusion(cfg, docs)
    fused = fusion.score_matrix(q)
    top_idx = np.argsort(-fused, axis=1)[:, :top_n]              # (nq, top_n)
    fus_top = np.take_along_axis(fused, top_idx, axis=1)

    if args.fusion_only:
        blended = fus_top; mode = "fusion-only (НЕ прод)"
    else:
        if CACHE.exists() and not args.refresh_ce:
            z = np.load(CACHE)
            ce_top = z["ce_top"]
            assert z["top_idx"].shape == top_idx.shape, "кеш устарел — запусти --refresh-ce"
            print(f"CE из кеша {CACHE}")
        else:
            from src.rerank import CrossEncoderReranker, ce_materials
            d = cfg["dense"]
            ce = CrossEncoderReranker(rr["model_name"], rr.get("model_revision"),
                                      batch_size=rr.get("batch_size", 64), device=d.get("device"))
            _, _, ce_top = ce_materials(fusion, dense, ce, q, top_n=top_n)
            CACHE.parent.mkdir(exist_ok=True)
            np.savez(CACHE, top_idx=top_idx, fus_top=fus_top, ce_top=ce_top)
            print(f"CE посчитан и закеширован → {CACHE}")
        lam = rr.get("blend_lambda", 0.4)
        blended = (1 - lam) * _minmax(fus_top) + lam * _minmax(ce_top)
        mode = f"ПРОД CE-blend (λ={lam})"

    order = np.argsort(-blended, axis=1)                        # порядок кандидатов
    # финальный ранжированный список article_id (кандидаты, до top_n)
    ranked_ids = [[int(ids[top_idx[qi, j]]) for j in order[qi]] for qi in range(nq)]
    cand_ids = [set(int(ids[top_idx[qi, j]]) for j in range(top_n)) for qi in range(nq)]

    # Ранг каждого дока по ОТДЕЛЬНЫМ веткам (для оценки: вытащит ли LTR промах).
    from src.fusion import scores_to_ranks
    branch_names = ["bm25", "char", "dense"][: len(fusion.retrievers)]
    R_branch = [scores_to_ranks(r.score_matrix(q)) for r in fusion.retrievers]

    rows = []
    for qi in range(nq):
        gt = [int(x) for x in g[qi]]
        pred10 = ranked_ids[qi][:10]
        ap = ap_at_k(pred10, set(gt), 10)
        rank_of = {a_: (ranked_ids[qi].index(a_) + 1 if a_ in ranked_ids[qi] else 10**6) for a_ in gt}
        found = [a_ for a_ in gt if rank_of[a_] <= 10]
        missed = [a_ for a_ in gt if rank_of[a_] > 10]
        in_cand_missed = [a_ for a_ in missed if a_ in cand_ids[qi]]  # ranking-loss
        oov_missed = [a_ for a_ in missed if a_ not in cand_ids[qi]]  # recall-потолок
        # близкий дубль-дистрактор: не-GT в top-10 с высоким title-Jaccard к GT
        gt_titles = [gt_tok[a_] for a_ in gt if a_ in gt_tok]
        distractor = 0
        for a_ in pred10:
            if a_ in gt:
                continue
            jt = _toks(title.get(a_, ""))
            if any(_jaccard(jt, gtt) >= 0.6 for gtt in gt_titles):
                distractor += 1
        best_gt_rank = min(rank_of.values()) if rank_of else 10**6
        # для ranking-loss промахов: лучший (мин) ранг по одной ветке + КАКАЯ ветка
        recover_branch_rank = 10**6
        recover_branch = ""
        rec_ranks: dict[str, int] = {}
        for a_ in in_cand_missed:
            didx = id2idx[a_]
            rks = [int(R[qi, didx]) for R in R_branch]
            mn = min(rks)
            if mn < recover_branch_rank:
                recover_branch_rank = mn
                recover_branch = branch_names[int(np.argmin(rks))]
                rec_ranks = dict(zip(branch_names, rks))
        rows.append({
            "query_id": qids[qi], "query": q[qi], "n_gt": len(gt), "ap10": round(ap, 4),
            "n_found": len(found), "n_missed": len(missed),
            "best_gt_rank": best_gt_rank,
            "ml_tail": len(gt) >= 2 and best_gt_rank <= 3 and len(missed) > 0,  # 1-я нашлась, хвост нет
            "ranking_loss_missed": len(in_cand_missed),
            "recall_ceiling_missed": len(oov_missed),
            "recover_branch_rank": recover_branch_rank,  # мин ранг промаха по лучшей ветке
            "recover_branch": recover_branch,            # КАКАЯ ветка вытаскивает
            "rec_rank_bm25": rec_ranks.get("bm25", -1),
            "rec_rank_char": rec_ranks.get("char", -1),
            "rec_rank_dense": rec_ranks.get("dense", -1),
            "near_dup_distractor": distractor,
            "missed_ids": " ".join(map(str, missed)),
            "top5_pred": " | ".join(title.get(a_, "?")[:40] for a_ in pred10[:5]),
        })
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)

    # ---------------- Сводка ----------------
    n = len(df)
    print(f"\n=== Paired per-query error analysis [{mode}] ===")
    print(f"CSV: {OUT}   запросов: {n}   MAP@10={df['ap10'].mean():.4f}")

    perfect = (df["ap10"] >= 0.999).sum()
    zero = (df["ap10"] <= 1e-9).sum()
    partial = n - perfect - zero
    print("\nбакеты AP@10:")
    print(f"  perfect (AP=1):   {perfect:3d} ({perfect/n:.1%})")
    print(f"  partial (0<AP<1): {partial:3d} ({partial/n:.1%})")
    print(f"  zero (AP=0):      {zero:3d} ({zero/n:.1%})")

    print("\nпо мультилейблу:")
    for k in sorted(df["n_gt"].unique()):
        sub = df[df["n_gt"] == k]
        print(f"  |GT|={k}: {len(sub):3d} запр.  ср.AP={sub['ap10'].mean():.4f}  "
              f"полн.покрытие={((sub['n_missed']==0).mean()):.1%}")

    imperfect = df[df["ap10"] < 0.999]
    print(f"\nсреди {len(imperfect)} непокрытых запросов (AP<1):")
    print(f"  мультилейбл-хвост (1-я GT в top-3, хвост потерян): {imperfect['ml_tail'].sum()}")
    print(f"  есть ranking-loss промах (GT в кандидатах, не top-10): {(imperfect['ranking_loss_missed']>0).sum()}")
    print(f"  есть recall-потолок (GT вне кандидатов):               {(imperfect['recall_ceiling_missed']>0).sum()}")
    print(f"  есть близкий дубль-дистрактор в top-10 (Jaccard≥0.6):  {(imperfect['near_dup_distractor']>0).sum()}")

    # --- Вердикт по LTR: восстановимы ли ranking-loss промахи одной веткой? ---
    rl = imperfect[imperfect["ranking_loss_missed"] > 0]
    recoverable = (rl["recover_branch_rank"] <= 10).sum()   # какая-то ветка ставит GT в top-10
    top3_recov = (rl["recover_branch_rank"] <= 3).sum()
    hard = (rl["recover_branch_rank"] > 10).sum()           # GT низко ВО ВСЕХ ветках
    print(f"\n=== LTR-виабельность (ranking-loss промахи, {len(rl)} запр.) ===")
    print(f"  восстановимо: лучшая ветка ставит промах в top-10:  {recoverable} ({recoverable/max(len(rl),1):.0%})")
    print(f"    из них в top-3 хотя бы одной ветки:                {top3_recov}")
    print(f"  тяжёлые: промах >10 во ВСЕХ ветках (LTR бессилен):  {hard} ({hard/max(len(rl),1):.0%})")
    print("  → много recoverable → LTR/перевзвешивание оправдан; доминируют hard → потолок моделей")

    # --- Зонд веток: КТО вытаскивает recoverable + недовзвешена ли ветка ---
    recov = rl[rl["recover_branch_rank"] <= 10]
    print(f"\n=== Зонд веток (recoverable {len(recov)}): какая ветка вытаскивает ===")
    print("  распределение вытаскивающей ветки:",
          recov["recover_branch"].value_counts().to_dict())
    # ключ: dense уже ставит GT в top-10, но blended/CE топит? (тогда виноват CE, не веса)
    dense_also = ((recov["rec_rank_dense"] >= 1) & (recov["rec_rank_dense"] <= 10)).sum()
    lex_saves = (((recov["rec_rank_dense"] > 10) | (recov["rec_rank_dense"] < 0)) &
                 (recov["recover_branch"].isin(["bm25", "char"]))).sum()
    print(f"  dense сам ставит промах в top-10 (значит CE/blend топит, не веса): {dense_also}")
    print(f"  лексика спасает там, где dense >10 (лексика недовзвешена?):        {lex_saves}")
    print("  → dense_also доминирует → чинить CE-blend, не веса/LTR; lex_saves много → re-tune RRF/LTR")

    print("\nхудшие 10 запросов (низ AP, есть ranking-loss):")
    worst = imperfect[imperfect["ranking_loss_missed"] > 0].nsmallest(10, "ap10")
    for _, r in worst.iterrows():
        print(f"  q{r['query_id']} AP={r['ap10']:.2f} |GT|={r['n_gt']} miss={r['missed_ids']} "
              f"dup={r['near_dup_distractor']} :: {r['query'][:55]}")


if __name__ == "__main__":
    main()
