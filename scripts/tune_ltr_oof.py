"""LTR (LambdaMART) с честной 5-fold OOF оценкой (TODO Фаза 11).

Учим LGBMRanker на фичах (scripts/build_ltr_features.py) предсказывать релевантность
кандидата, group по запросу. Оценка ТОЛЬКО out-of-fold: на каждом фолде учим на 4/5
запросов, ранжируем held-out 1/5; OOF-preds по всем 500 меряем один раз. Параметры
фиксированы консервативно (борьба с переобучением на 500 запросов), БЕЗ per-fold
подбора — иначе OOF нечестен.

Baseline = прод CE-blend (λ из конфига), восстановлен из фич-колонок rrf_score/ce_score
на ТЕХ ЖЕ кандидатах. Ship LTR только если OOF Δ>0 вне пересечения bootstrap CI.

Запуск:  uv run python -m scripts.tune_ltr_oof   (оффлайн, без моделей — только npz)
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

# LGBMRanker fit получает numpy без имён колонок → sklearn шлёт безобидный
# UserWarning про feature names. Функционально ни на что не влияет — глушим.
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

from src.config import load_config
from src.data import load_calibration
from src.metrics import map_at_k_bootstrap, map_at_k_bootstrap_paired

FEAT = Path(__file__).resolve().parent.parent / "artifacts" / "ltr_features.npz"

# Консервативные параметры против переобучения на 500 запросов (фиксированы, не тюним).
LGB_PARAMS = dict(
    objective="lambdarank", metric="ndcg", n_estimators=300, learning_rate=0.05,
    num_leaves=15, min_child_samples=50, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8, reg_lambda=5.0, random_state=42, n_jobs=-1, verbose=-1,
)


def _minmax_rows(x: np.ndarray) -> np.ndarray:
    lo = x.min(axis=1, keepdims=True); hi = x.max(axis=1, keepdims=True)
    return (x - lo) / np.clip(hi - lo, 1e-9, None)


def main() -> None:
    import lightgbm as lgb

    cfg = load_config(); seed = cfg.get("seed", 42)
    lam = cfg["rerank"].get("blend_lambda", 0.4)
    z = np.load(FEAT, allow_pickle=True)
    X = z["X"]; y = z["y"]; row_qidx = z["row_qidx"]; row_aid = z["row_aid"]
    top_n = int(z["top_n"]); feat_names = list(z["feat_names"])
    qids = z["qids"]
    nq = len(qids)

    cal = load_calibration(path=cfg["paths"].get("calibration"))
    qid2gt = {int(r.query_id): set(int(x) for x in r.ground_truth)
              for r in cal.itertuples(index=False)}
    gts = [qid2gt[int(qid)] for qid in qids]

    # rows сгруппированы по qi возрастанию, ровно top_n на запрос
    qrows = [np.where(row_qidx == qi)[0] for qi in range(nq)]

    # ---- baseline: прод CE-blend из фич-колонок (те же кандидаты) ----
    fi = {n: i for i, n in enumerate(feat_names)}
    rrf = X[:, fi["rrf_score"]].reshape(nq, top_n)
    ce = X[:, fi["ce_score"]].reshape(nq, top_n)
    aid = row_aid.reshape(nq, top_n)
    blended = (1 - lam) * _minmax_rows(rrf) + lam * _minmax_rows(ce)

    def preds_from_scores(score_mat):
        out = []
        for qi in range(nq):
            order = np.argsort(-score_mat[qi])[:10]
            out.append([int(aid[qi, j]) for j in order])
        return out

    base_preds = preds_from_scores(blended)
    fus_preds = preds_from_scores(rrf)

    # ---- LTR 5-fold OOF ----
    rng = np.random.default_rng(seed)
    perm = rng.permutation(nq)
    folds = np.array_split(perm, 5)

    oof_scores = np.full(nq * top_n, np.nan, dtype=np.float32)
    for fi_ in range(5):
        test_q = folds[fi_]
        train_q = np.concatenate([folds[j] for j in range(5) if j != fi_])
        tr_rows = np.concatenate([qrows[qi] for qi in train_q])
        group = [top_n] * len(train_q)
        model = lgb.LGBMRanker(**LGB_PARAMS)
        model.fit(X[tr_rows], y[tr_rows], group=group)
        for qi in test_q:
            oof_scores[qrows[qi]] = model.predict(X[qrows[qi]], validate_features=False)

    ltr_mat = oof_scores.reshape(nq, top_n)
    ltr_preds = preds_from_scores(ltr_mat)

    # ---- метрики ----
    def report(name, preds):
        m, lo, hi = map_at_k_bootstrap(preds, gts, 10, seed=seed)
        print(f"  {name:22s} MAP@10 = {m:.4f} [{lo:.4f}, {hi:.4f}]")
        return m, lo, hi

    print("\n=== OOF сравнение (500 запросов, те же кандидаты) ===")
    _ = report("pure-fusion (RRF)", fus_preds)
    mb, blo, bhi = report(f"CE-blend λ={lam} (прод)", base_preds)
    ml, llo, lhi = report("LTR LambdaMART OOF", ltr_preds)

    # НЕЗАВИСИМЫЕ CI (грубо, переоценивает неопределённость разности)
    overlap = not (llo > bhi or blo > lhi)
    print(f"\nΔ(LTR − CE-blend) = {ml - mb:+.4f}")
    print(f"  наивно (пересечение независимых CI): {'в CI' if overlap else 'вне CI'}")

    # PAIRED bootstrap разности — корректный тест (те же запросы, скорр. ошибки)
    dp, dlo, dhi = map_at_k_bootstrap_paired(ltr_preds, base_preds, gts, 10, seed=seed)
    sig = not (dlo <= 0.0 <= dhi)
    verdict = ("ЗНАЧИМ (0 вне CI) → кандидат в прод/сабмит #3" if sig and dp > 0
               else "не значим (0 в CI) → шум, НЕ отправлять")
    print(f"  paired Δ = {dp:+.4f} [{dlo:+.4f}, {dhi:+.4f}] → {verdict}")

    # ---- важность фич (обучение на всех данных, только для интуиции) ----
    full = lgb.LGBMRanker(**LGB_PARAMS)
    full.fit(X, y, group=[top_n] * nq)
    imp = sorted(zip(feat_names, full.feature_importances_), key=lambda t: -t[1])
    print("\nважность фич (gain, full-fit, только инсайт):")
    for n, v in imp:
        print(f"  {n:20s} {v}")


if __name__ == "__main__":
    main()
