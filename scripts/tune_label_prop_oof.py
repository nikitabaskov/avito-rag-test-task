"""Query-to-query label propagation — честный 5-fold OOF пробник (TODO Фаза 12).

Для каждого held-out запроса ищем ближайшие ЗАПРОСЫ из train-фолда и агрегируем их
ground_truth (взвешенно по похожести) → propagation-скор по статьям. Смешиваем с прод
CE-blend (реранк тех же кандидатов). Оценка ТОЛЬКО out-of-fold: соседи и их метки —
из train-фолда, целевой запрос — из held-out. Base CE-blend восстановлен из
`artifacts/ltr_features.npz` (те же кандидаты, что tune_ltr_oof).

Backend похожести здесь — **char-tfidf по тексту запросов** (offline, без HF-весов):
нижняя оценка сигнала. Прод-сигнал — dense query-эмбеддинги (RoSBERTa), сильнее; его
считать с весами (`--dense`, требует HF_HUB_OFFLINE-кэш). Если char-tfilf уже даёт
значимый прирост — dense тем более; если нет — dense ещё может (сильнее семантика).

μ выбирается на тех же 500 (оптимистично) — служебный пик кривой. Решающее число —
paired bootstrap лучшего μ против base. Если и он в CI → сигнала нет и на пике.

Запуск:  uv run python -m scripts.tune_label_prop_oof            (char-tfidf, offline)
         HF_HUB_OFFLINE=1 uv run python -m scripts.tune_label_prop_oof --dense
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.config import load_config
from src.data import load_calibration
from src.label_prop import (
    blend, cosine_sim, minmax_rows, preds_from_scores, prop_to_candidate_matrix,
    propagate,
)
from src.metrics import map_at_k_bootstrap, map_at_k_bootstrap_paired

FEAT = Path(__file__).resolve().parent.parent / "artifacts" / "ltr_features.npz"


def query_vectors(queries: list[str], dense: bool, cfg):
    """Векторы запросов для похожести. char-tfilf (offline) или dense RoSBERTa."""
    if not dense:
        from sklearn.feature_extraction.text import TfidfVectorizer

        ct = cfg["lexical"]["char_tfidf"]
        vec = TfidfVectorizer(analyzer=ct["analyzer"], ngram_range=tuple(ct["ngram_range"]))
        return vec.fit_transform(queries)             # sparse (nq, V)
    from src.dense import DenseRetriever

    d = cfg["dense"]
    dr = DenseRetriever(
        d["model_name"], d["model_revision"], d["query_prefix"],
        d["passage_prefix"], d["batch_size"], device=d.get("device"),
    )
    return dr.encode_queries(queries)                 # без корпуса — только encode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", action="store_true", help="dense RoSBERTa backend (нужны веса)")
    ap.add_argument("--k", type=int, default=10, help="соседей-запросов")
    ap.add_argument("--temp", type=float, default=1.0, help="заострение веса sim**temp")
    args = ap.parse_args()

    cfg = load_config()
    seed = cfg.get("seed", 42)
    lam = cfg["rerank"].get("blend_lambda", 0.4)

    z = np.load(FEAT, allow_pickle=True)
    X = z["X"]; row_aid = z["row_aid"]
    top_n = int(z["top_n"]); feat_names = list(z["feat_names"])
    qids = z["qids"]; nq = len(qids)

    cal = load_calibration(path=cfg["paths"].get("calibration"))
    qid2gt = {int(r.query_id): set(int(x) for x in r.ground_truth)
              for r in cal.itertuples(index=False)}
    qid2txt = {int(r.query_id): r.query_text for r in cal.itertuples(index=False)}
    gts = [qid2gt[int(q)] for q in qids]
    queries = [qid2txt[int(q)] for q in qids]

    fi = {n: i for i, n in enumerate(feat_names)}
    rrf = X[:, fi["rrf_score"]].reshape(nq, top_n)
    ce = X[:, fi["ce_score"]].reshape(nq, top_n)
    aid = row_aid.reshape(nq, top_n)
    base = (1 - lam) * minmax_rows(rrf) + lam * minmax_rows(ce)   # прод CE-blend
    base_preds = preds_from_scores(base, aid, 10)

    QV = query_vectors(queries, args.dense, cfg)

    # 5-fold OOF: propagation-скор кандидатов + global popularity prior (диагностика
    # концентрации). Соседи/частоты — только из train-фолда, target — held-out.
    rng = np.random.default_rng(seed)
    perm = rng.permutation(nq)
    folds = np.array_split(perm, 5)
    prop_cand = np.zeros((nq, top_n), dtype=np.float32)
    prior_cand = np.zeros((nq, top_n), dtype=np.float32)
    for f in range(5):
        tgt = folds[f]
        src = np.concatenate([folds[j] for j in range(5) if j != f])
        sim = cosine_sim(QV[tgt], QV[src])                       # (|tgt|, |src|)
        src_gts = [gts[int(s)] for s in src]
        prop = propagate(sim, src_gts, k=args.k, temp=args.temp)
        pc = prop_to_candidate_matrix(prop, aid[tgt])
        freq: dict[int, int] = {}                                # частота GT статей в train
        for s in src:
            for a in gts[int(s)]:
                freq[a] = freq.get(a, 0) + 1
        for ii, qi in enumerate(tgt):
            prop_cand[qi] = pc[ii]
            for j in range(top_n):
                prior_cand[qi, j] = freq.get(int(aid[qi, j]), 0)

    covered = int((prop_cand.sum(axis=1) > 0).sum())

    def report(name, preds):
        m, lo, hi = map_at_k_bootstrap(preds, gts, 10, seed=seed)
        print(f"  {name:30s} MAP@10 = {m:.4f} [{lo:.4f}, {hi:.4f}]")
        return m

    def sweep(name, cand):
        """Лучший μ по OOF (оптимистичный пик), вернуть (μ, preds)."""
        bm, bmu, bp = -1.0, 0.0, base_preds
        for mu in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
            preds = preds_from_scores(blend(base, cand, mu), aid, 10)
            m, _, _ = map_at_k_bootstrap(preds, gts, 10, seed=seed)
            if m > bm:
                bm, bmu, bp = m, mu, preds
        print(f"  {name:30s} best μ={bmu:.2f}  MAP@10 = {bm:.4f}")
        return bmu, bp

    backend = "dense-RoSBERTa" if args.dense else "char-tfidf"
    print(f"\n=== label-prop OOF (backend={backend}, k={args.k}, temp={args.temp}) ===")
    report("base CE-blend (прод)", base_preds)
    print(f"  (запросов с ненулевым prop среди кандидатов: {covered}/{nq})\n")

    # декомпозиция: сколько прироста — запрещённый prior концентрации vs query-сигнал
    print("--- декомпозиция прироста ---")
    _, prior_preds = sweep("+ global prior (query-agnostic)", prior_cand)
    _, prop_preds = sweep("+ query-sim propagation", prop_cand)

    def paired(a, b, label):
        d, lo, hi = map_at_k_bootstrap_paired(a, b, gts, 10, seed=seed)
        sig = "ЗНАЧИМ" if not (lo <= 0.0 <= hi) else "в CI (шум)"
        print(f"  {label:38s} Δ={d:+.4f} [{lo:+.4f}, {hi:+.4f}] → {sig}")

    print("\n--- значимость ---")
    paired(prior_preds, base_preds, "global-prior vs base (ЗАПРЕЩЁН §3.5)")
    paired(prop_preds, base_preds, "prop vs base (всего)")
    paired(prop_preds, prior_preds, "prop vs prior (ЛЕГИТ query-сигнал)")

    # prior-подавленный вариант: lift = prop / (freq+α)^β. β=0 → сырой prop (с prior),
    # β=1 → полный lift (marginal убран, но топит правильные-и-популярные). Свип β.
    print("\n--- prior-подавленный lift = prop/(freq+α)^β (α=1) ---")
    best_lift = (-1.0, 0.0, 0.0, base_preds)
    for beta in (0.5, 1.0, 1.5):
        lift = prop_cand / np.power(prior_cand + 1.0, beta)
        mu, preds = sweep(f"lift β={beta}", lift)
        m, _, _ = map_at_k_bootstrap(preds, gts, 10, seed=seed)
        if m > best_lift[0]:
            best_lift = (m, beta, mu, preds)
    _, bB, bMu, lift_preds = best_lift
    print(f"  лучший lift: β={bB} μ={bMu:.2f} MAP@10={best_lift[0]:.4f}")
    paired(lift_preds, base_preds, "lift vs base (переносимо-правдоподобно)")
    paired(lift_preds, prior_preds, "lift vs global-prior")

    print("\nВЫВОД: prop-vs-base раздувает запрещённый popularity-prior концентрации")
    print("(не переносится на test). Легитимен prop-vs-prior + lift-vs-base (marginal подавлен).")
    if not args.dense:
        print("char-tfidf — нижняя оценка query-компонента; dense сильнее: --dense с весами.")


if __name__ == "__main__":
    main()
