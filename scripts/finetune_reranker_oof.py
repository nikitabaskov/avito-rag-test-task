"""Fine-tune cross-encoder reranker на (query, passage) с hard negatives — OOF-гейт.

Ревью #2, tretий рычаг: дообучить bge-reranker-v2-m3 на разметке calibration, чтобы
он лучше упорядочивал кандидатов (прямая атака на ranking-loss, README §14.3). Позитивы
= (query, best_passage(GT)); hard negatives = top-ранговые НЕ-GT кандидаты фьюжна
(те, что стоят выше/рядом с GT — именно их надо продавить вниз).

Оценка ТОЛЬКО OOF: обучаем на train-фолдах, реранкуем held-out, MAP@10, paired
bootstrap vs zero-shot CE-blend (baseline из artifacts/ce_prod_cal.npz). λ=0.4
фиксирован (как прод — без доп. подгонки). Дообучение 568M на 500 запросах — риск
переобучения; OOF честно покажет, помогает ли.

Запуск:
  смоук (train/dev 400/100):  HF_HUB_OFFLINE=1 uv run python -m scripts.finetune_reranker_oof --split
  полный OOF (5-fold):        HF_HUB_OFFLINE=1 uv run python -m scripts.finetune_reranker_oof --folds 5
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from src.config import load_config
from src.data import load_articles, load_calibration
from src.label_prop import minmax_rows, preds_from_scores
from src.metrics import map_at_k, map_at_k_bootstrap, map_at_k_bootstrap_paired
from src.predict import build_fusion
from src.preprocess import build_article_docs, preprocess_query

CE_CACHE = Path(__file__).resolve().parent.parent / "artifacts" / "ce_prod_cal.npz"


def train_ce(model_name, revision, device, pairs, labels, epochs, lr, batch, seed, max_len):
    """Дообучить CrossEncoder на (query,passage,label), вернуть обученную модель."""
    from datasets import Dataset
    from sentence_transformers import CrossEncoder
    from sentence_transformers.cross_encoder import (
        CrossEncoderTrainer, CrossEncoderTrainingArguments,
    )
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

    model = CrossEncoder(model_name, revision=revision, num_labels=1,
                         device=device, max_length=max_len)
    ds = Dataset.from_dict({
        "query": [p[0] for p in pairs],
        "passage": [p[1] for p in pairs],
        "label": [float(x) for x in labels],
    })
    with tempfile.TemporaryDirectory() as tmp:
        args = CrossEncoderTrainingArguments(
            output_dir=tmp, num_train_epochs=epochs, per_device_train_batch_size=batch,
            learning_rate=lr, warmup_ratio=0.1, bf16=True, seed=seed,
            report_to=[], logging_steps=10_000, save_strategy="no", dataloader_drop_last=False,
        )
        CrossEncoderTrainer(model=model, args=args,
                            train_dataset=ds, loss=BinaryCrossEntropyLoss(model)).train()
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", action="store_true", help="смоук: один train/dev 400/100")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--nneg", type=int, default=20, help="hard negatives на запрос")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    cfg = load_config()
    seed = cfg.get("seed", 42)
    lam = cfg["rerank"].get("blend_lambda", 0.4)
    top_n = int(cfg["fusion"]["top_n"])
    rr = cfg["rerank"]
    dev = cfg["dense"].get("device")
    max_len = rr.get("max_length", 512)

    a = load_articles(path=cfg["paths"].get("articles"))
    cal = load_calibration(path=cfg["paths"].get("calibration"))
    docs = build_article_docs(a, cfg)
    q = cal["query_text"].tolist()
    gts = [set(int(x) for x in g) for g in cal["ground_truth"].tolist()]
    nq = len(q)

    fusion, dense = build_fusion(cfg, docs)
    ids = np.asarray(fusion.article_ids)
    fused = fusion.score_matrix(q)
    top_idx = np.argsort(-fused, axis=1)[:, :top_n]            # (nq, top_n) doc-индексы
    fus_top = np.take_along_axis(fused, top_idx, axis=1)
    best_pass = dense.best_passage_idx(q)                      # (nq, ndocs)
    qn = [preprocess_query(x) for x in q]

    # zero-shot CE baseline из кеша (aligned к top_idx)
    assert CE_CACHE.exists() and np.array_equal(np.load(CE_CACHE)["top_idx"], top_idx), \
        "ce_prod_cal.npz не совпал с top_idx — пересобрать error_analysis_paired"
    ce0 = np.load(CE_CACHE)["ce_top"]                          # (nq, top_n)

    aid = ids[top_idx]                                         # (nq, top_n) article_id

    def passage_of(qi, j):
        return dense.passages_raw[best_pass[qi, int(top_idx[qi, j])]]

    def make_pairs(qidx):
        pairs, labels = [], []
        for qi in qidx:
            gt = gts[qi]
            pos_j = [j for j in range(top_n) if int(aid[qi, j]) in gt]
            neg_j = [j for j in range(top_n) if int(aid[qi, j]) not in gt][:args.nneg]
            for j in pos_j:
                pairs.append((qn[qi], passage_of(qi, j))); labels.append(1.0)
            for j in neg_j:
                pairs.append((qn[qi], passage_of(qi, j))); labels.append(0.0)
        return pairs, labels

    def score_ft(model, qidx):
        """Реранк held-out: (|qidx|, top_n) скоры дообученной модели."""
        pairs, idxmap = [], []
        for qi in qidx:
            for j in range(top_n):
                pairs.append((qn[qi], passage_of(qi, j))); idxmap.append((qi, j))
        s = model.predict(pairs, batch_size=64, convert_to_numpy=True, show_progress_bar=False)
        out = np.zeros((nq, top_n), dtype=np.float32)
        for (qi, j), v in zip(idxmap, s):
            out[qi, j] = float(v)
        return out

    def blend_preds(ce_mat, qidx):
        preds, gg = [], []
        for qi in qidx:
            b = (1 - lam) * minmax_rows(fus_top[qi:qi + 1])[0] + lam * minmax_rows(ce_mat[qi:qi + 1])[0]
            preds.append([int(a) for a in aid[qi][np.argsort(-b)[:10]]])
            gg.append(gts[qi])
        return preds, gg

    rng = np.random.default_rng(seed)
    perm = rng.permutation(nq)

    if args.split:
        dev_q = perm[:100]; tr_q = perm[100:]
        print(f"смоук: train={len(tr_q)} dev={len(dev_q)}, nneg={args.nneg} epochs={args.epochs} lr={args.lr}")
        pairs, labels = make_pairs(tr_q)
        print(f"train-пар: {len(pairs)} ({int(sum(labels))} поз)")
        model = train_ce(rr["model_name"], rr.get("model_revision"), dev, pairs, labels,
                         args.epochs, args.lr, args.batch, seed, max_len)
        ce_ft = score_ft(model, dev_q)
        ft_preds, gg = blend_preds(ce_ft, dev_q)
        base_preds, _ = blend_preds(ce0, dev_q)
        print(f"  dev zero-shot CE-blend: MAP@10 = {map_at_k(base_preds, gg, 10):.4f}")
        print(f"  dev fine-tuned CE-blend: MAP@10 = {map_at_k(ft_preds, gg, 10):.4f}")
        return

    # полный 5-fold OOF
    folds = np.array_split(perm, args.folds)
    ce_ft_all = np.zeros((nq, top_n), dtype=np.float32)
    for f in range(args.folds):
        test_q = folds[f]
        train_q = np.concatenate([folds[j] for j in range(args.folds) if j != f])
        pairs, labels = make_pairs(train_q)
        print(f"fold {f}: train={len(train_q)} пар={len(pairs)} → обучение…", flush=True)
        model = train_ce(rr["model_name"], rr.get("model_revision"), dev, pairs, labels,
                         args.epochs, args.lr, args.batch, seed, max_len)
        s = score_ft(model, test_q)
        for qi in test_q:
            ce_ft_all[qi] = s[qi]
        del model

    all_q = np.arange(nq)
    ft_preds, gg = blend_preds(ce_ft_all, all_q)
    base_preds, _ = blend_preds(ce0, all_q)
    mb, blo, bhi = map_at_k_bootstrap(base_preds, gg, 10, seed=seed)
    mf, flo, fhi = map_at_k_bootstrap(ft_preds, gg, 10, seed=seed)
    dp, dlo, dhi = map_at_k_bootstrap_paired(ft_preds, base_preds, gg, 10, seed=seed)
    sig = "ЗНАЧИМ" if not (dlo <= 0 <= dhi) else "в CI (шум)"
    print("\n=== fine-tune reranker OOF (5-fold) ===")
    print(f"  zero-shot CE-blend  MAP@10 = {mb:.4f} [{blo:.4f}, {bhi:.4f}]")
    print(f"  fine-tuned CE-blend MAP@10 = {mf:.4f} [{flo:.4f}, {fhi:.4f}]")
    print(f"  paired Δ = {dp:+.4f} [{dlo:+.4f}, {dhi:+.4f}] → {sig}")


if __name__ == "__main__":
    main()
