"""Честная nested-CV оценка marginal-free label propagation (β=1, §3.5-compliant).

Внешние 5 фолдов = оценка переноса; внутри каждого train-фолда выбираем (μ,k,temp)
по inner-OOF, применяем к held-out outer-фолду с propagation ТОЛЬКО от outer-train
(как прод: test-соседи из всех calibration). freq (marginal-знаменатель) — тоже из
train. Ни один гиперпараметр не видит outer-test → число не оптимистично.

lift = prop/(freq+α)^β, β=1 фиксирован (marginal подавлен, выбор пользователя).
Base CE-blend — из artifacts/ltr_features.npz (те же кандидаты). Dense query-эмбеддинги
считаем один раз (RoSBERTa).

Запуск:  HF_HUB_OFFLINE=1 uv run python -m scripts.eval_labelprop_nested
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from src.config import load_config
from src.data import load_calibration
from src.dense import DenseRetriever
from src.label_prop import (
    blend, cosine_sim, freq_from_gts, freq_matrix, minmax_rows, preds_from_scores,
    prop_to_candidate_matrix, propagate,
)
from src.metrics import map_at_k, map_at_k_bootstrap, map_at_k_bootstrap_paired

FEAT = Path(__file__).resolve().parent.parent / "artifacts" / "ltr_features.npz"
BETA, ALPHA = 1.0, 1.0
GRID = [(mu, k, t) for mu in (0.2, 0.3, 0.4, 0.5)
        for k in (5, 10, 20) for t in (1.0, 2.0)]


def main() -> None:
    cfg = load_config()
    seed = cfg.get("seed", 42)
    lam = cfg["rerank"].get("blend_lambda", 0.4)

    z = np.load(FEAT, allow_pickle=True)
    X = z["X"]; row_aid = z["row_aid"]; top_n = int(z["top_n"])
    fn = list(z["feat_names"]); qids = z["qids"]; nq = len(qids)
    fi = {n: i for i, n in enumerate(fn)}
    rrf = X[:, fi["rrf_score"]].reshape(nq, top_n)
    ce = X[:, fi["ce_score"]].reshape(nq, top_n)
    aid = row_aid.reshape(nq, top_n)
    base = (1 - lam) * minmax_rows(rrf) + lam * minmax_rows(ce)

    cal = load_calibration(path=cfg["paths"].get("calibration"))
    qid2gt = {int(r.query_id): set(int(x) for x in r.ground_truth)
              for r in cal.itertuples(index=False)}
    qid2txt = {int(r.query_id): r.query_text for r in cal.itertuples(index=False)}
    gts = [qid2gt[int(q)] for q in qids]
    queries = [qid2txt[int(q)] for q in qids]

    d = cfg["dense"]
    dr = DenseRetriever(d["model_name"], d["model_revision"], d["query_prefix"],
                        d["passage_prefix"], d["batch_size"], device=d.get("device"))
    QV = dr.encode_queries(queries)                              # (nq, dim)

    def scores(tgt, src, mu, k, temp):
        """blended скоры (|tgt|, top_n): propagation от src, lift, blend с base."""
        sim = cosine_sim(QV[tgt], QV[src])
        prop = propagate(sim, [gts[int(s)] for s in src], k=k, temp=temp)
        pc = prop_to_candidate_matrix(prop, aid[tgt])
        fr = freq_matrix(freq_from_gts([gts[int(s)] for s in src]), aid[tgt])
        lift = pc / np.power(fr + ALPHA, BETA)
        return blend(base[tgt], lift, mu)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(nq)
    outer = np.array_split(perm, 5)
    oof_preds: list[list[int]] = [None] * nq       # type: ignore
    picks = []
    for oi in range(5):
        otest = outer[oi]
        otrain = np.concatenate([outer[j] for j in range(5) if j != oi])
        # inner: выбрать (μ,k,temp) по inner-OOF на otrain
        inner = np.array_split(rng.permutation(otrain), 5)
        best = (-1.0, None)
        for params in GRID:
            ipreds, iq = [], []
            for ii in range(5):
                itest = inner[ii]
                itrain = np.concatenate([inner[j] for j in range(5) if j != ii])
                sc = scores(itest, itrain, *params)
                for r, qi in enumerate(itest):
                    ipreds.append([int(a) for a in aid[qi][np.argsort(-sc[r])[:10]]])
                    iq.append(int(qi))
            m = map_at_k(ipreds, [gts[q] for q in iq], 10)
            if m > best[0]:
                best = (m, params)
        params = best[1]
        picks.append(params)
        # применить к outer-test, соседи = весь otrain
        sc = scores(otest, otrain, *params)
        for r, qi in enumerate(otest):
            oof_preds[int(qi)] = [int(a) for a in aid[qi][np.argsort(-sc[r])[:10]]]
        print(f"  outer fold {oi}: inner-best (μ,k,temp)={params} inner-MAP={best[0]:.4f}")

    base_preds = preds_from_scores(base, aid, 10)
    mb, blo, bhi = map_at_k_bootstrap(base_preds, gts, 10, seed=seed)
    mo, olo, ohi = map_at_k_bootstrap(oof_preds, gts, 10, seed=seed)
    dp, dlo, dhi = map_at_k_bootstrap_paired(oof_preds, base_preds, gts, 10, seed=seed)
    sig = "ЗНАЧИМ" if not (dlo <= 0 <= dhi) else "в CI (шум)"

    print("\n=== nested-CV (честная оценка переноса, β=1 marginal-free) ===")
    print(f"  base CE-blend        MAP@10 = {mb:.4f} [{blo:.4f}, {bhi:.4f}]")
    print(f"  label-prop (nested)  MAP@10 = {mo:.4f} [{olo:.4f}, {ohi:.4f}]")
    print(f"  paired Δ = {dp:+.4f} [{dlo:+.4f}, {dhi:+.4f}] → {sig}")
    print(f"  выбранные (μ,k,temp) по фолдам: {Counter(picks).most_common()}")


if __name__ == "__main__":
    main()
