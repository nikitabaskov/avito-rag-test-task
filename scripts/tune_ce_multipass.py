"""Multi-passage CE (TODO Фаза 11, тяжёлое ранжирование).

Гипотеза: CE, видящий ОДИН лучший-по-dense пассаж, промахивается по длинным
многотемным статьям (dense мог выбрать не ту секцию; 33/137 промахов — длинные,
Фаза 7). Даём CE top-m пассажей на кандидата, агрегируем скор (max/mean/logsumexp/
blend), смешиваем с фьюжном по λ.

Оценка ЧЕСТНАЯ (правка методологии из ревью): 5-fold OOF — на каждом фолде
(agg, α, λ) выбираются на train-фолдах, предсказывается held-out; OOF-preds
собираются по всем 500 и меряются один раз. Никакой подгонки на тех же 500.
`max`+λ соответствует нынешнему прод-пайплайну (одно-пассажный CE-blend).

Запуск:  HF_HUB_OFFLINE=1 uv run python -m scripts.tune_ce_multipass --m 3 --folds 5
"""

import argparse
import time

import numpy as np

from src.config import load_config
from src.data import load_articles, load_calibration
from src.metrics import map_at_k, map_at_k_bootstrap, mean_recall_at_k
from src.predict import build_fusion
from src.preprocess import build_article_docs
from src.rerank import (
    CrossEncoderReranker,
    agg_ce,
    ce_blend_predict,
    ce_materials_multi,
)

# Пространство агрегаций: (method, alpha). alpha важен только для blend.
_METHODS: list[tuple[str, float]] = [
    ("max", 0.0),           # = нынешний прод (одно-пассажный эквивалент)
    ("mean", 0.0),
    ("logsumexp", 0.0),
    ("blend", 0.3),
    ("blend", 0.5),
    ("blend", 0.7),
]
_LAMBDAS = np.round(np.arange(0.0, 1.01, 0.1), 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=3, help="пассажей на кандидата в CE")
    ap.add_argument("--folds", type=int, default=5, help="k для OOF")
    args = ap.parse_args()

    cfg = load_config(); seed = cfg.get("seed", 42)
    a = load_articles(path=cfg["paths"].get("articles"))
    cal = load_calibration(path=cfg["paths"].get("calibration"))
    docs = build_article_docs(a, cfg)
    q = cal["query_text"].tolist(); g = cal["ground_truth"].tolist()
    ids = np.array([d.article_id for d in docs])
    nq = len(q)

    d = cfg["dense"]; f = cfg["fusion"]; rr = cfg["rerank"]
    t = time.time()
    fusion, dense = build_fusion(cfg, docs)
    ce = CrossEncoderReranker(rr["model_name"], rr.get("model_revision"),
                              batch_size=rr.get("batch_size", 64), device=d.get("device"))
    print("fit %.1fs" % (time.time() - t))

    top_n = f["top_n"]
    t = time.time()
    top_idx, fus_top, ce_pass = ce_materials_multi(fusion, dense, ce, q, top_n=top_n, m=args.m)
    print("CE inference %.1fs (N=%d, m=%d, пар≈%d)"
          % (time.time() - t, top_n, args.m, np.isfinite(ce_pass).sum()))

    def predict(sel, method, alpha, lam):
        ce_top = agg_ce(ce_pass[sel], method, alpha)
        return ce_blend_predict(ids, top_idx[sel], fus_top[sel], ce_top, lam, 10)

    def score(sel, gsel, method, alpha, lam):
        return map_at_k(predict(sel, method, alpha, lam), gsel, 10)

    # ---- 1) обзор на всех 500 (НЕ честно, только для интуиции) ----
    print("\n=== Full-cal свип (для интуиции, не hold-out) ===")
    print("method       α    best-λ  MAP@10")
    allsel = np.arange(nq)
    for method, alpha in _METHODS:
        best = max(((score(allsel, g, method, alpha, l), l) for l in _LAMBDAS),
                   key=lambda x: x[0])
        tag = f"{method}({alpha})" if method == "blend" else method
        print("  %-11s %.1f   %.1f    %.4f" % (tag, alpha, best[1], best[0]))

    # ---- 2) ЧЕСТНЫЙ 5-fold OOF ----
    print("\n=== %d-fold OOF (честная оценка) ===" % args.folds)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(nq)
    folds = np.array_split(perm, args.folds)

    oof_preds: list[list[int]] = [None] * nq  # type: ignore
    picks = []
    for fi, test_idx in enumerate(folds):
        train_idx = np.concatenate([folds[j] for j in range(args.folds) if j != fi])
        g_tr = [g[i] for i in train_idx]
        best = None
        for method, alpha in _METHODS:
            for lam in _LAMBDAS:
                s = score(train_idx, g_tr, method, alpha, lam)
                if best is None or s > best[0]:
                    best = (s, method, alpha, lam)
        _, method, alpha, lam = best
        picks.append((method, alpha, lam))
        preds = predict(test_idx, method, alpha, lam)
        for pos, i in enumerate(test_idx):
            oof_preds[i] = preds[pos]

    m_oof, lo, hi = map_at_k_bootstrap(oof_preds, g, 10, seed=seed)
    print("выбор по фолдам:", ["%s/α%.1f/λ%.1f" % p for p in picks])
    print("OOF MAP@10 = %.4f [%.4f, %.4f]  R@10 = %.4f"
          % (m_oof, lo, hi, mean_recall_at_k(oof_preds, g, 10)))

    # ---- 3) baseline: нынешний прод (max, λ=0.4) тем же OOF-протоколом ----
    base = [None] * nq  # type: ignore
    for test_idx in folds:
        preds = predict(test_idx, "max", 0.0, rr.get("blend_lambda", 0.4))
        for pos, i in enumerate(test_idx):
            base[i] = preds[pos]
    mb, blo, bhi = map_at_k_bootstrap(base, g, 10, seed=seed)
    print("\nBASELINE (одно-пассажный max, λ=%.1f) OOF MAP@10 = %.4f [%.4f, %.4f]"
          % (rr.get("blend_lambda", 0.4), mb, blo, bhi))
    delta = m_oof - mb
    overlap = not (lo > bhi or blo > hi)  # пересекаются ли CI
    verdict = ("реально помог" if delta > 0 and not overlap
               else "шум (CI пересекаются)" if overlap else "хуже baseline")
    print("Δ = %+.4f → %s" % (delta, verdict))


if __name__ == "__main__":
    main()
