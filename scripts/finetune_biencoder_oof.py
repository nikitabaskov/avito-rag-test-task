"""Fine-tune bi-encoder (RoSBERTa) contrastive — OOF-гейт (TODO Фаза 14 #2).

Ревью #3, рычаг #2: дообучить сам dense bi-encoder (RoSBERTa) через InfoNCE /
MultipleNegativesRankingLoss вместо cross-encoder (Фаза 13: CE был OOM + ~6ч/5-fold).
Bi-encoder тюнится на порядки быстрее — снимает главный блокер Фазы 13.

Позитивы = (query, best_passage(GT)) [лучший GT-пассаж по zero-shot dense].
Hard negatives = top-ранговые НЕ-GT кандидаты фьюжна (те, что стоят рядом с GT —
их надо оттолкнуть). MNRL добавляет ещё и in-batch negatives.

Три режима сплита:
  --split smoke     один train/dev 400/100 — быстрая проверка сырого сигнала (как Фаза 13).
  --split queries   query-level 5-fold OOF = ПРОД-ГЕЙТ (paired bootstrap vs zero-shot).
                    Меряем dense-only (прямой эффект на ветку) и fusion (прод-веса —
                    доживает ли прирост до ансамбля; Фаза 11: dense-гейны в fusion гибнут).
  --split articles  GroupKFold по article_id = ДИАГНОСТИКА против концентрации 79 (§3.5).
                    train-запросы НЕ касаются held-out группы статей; eval-запросы GT ⊆
                    held-out. Держится MAP → модель учит переносимую семантику query→passage.
                    Рушится → запоминание тех же 79 статей (ловушка Фазы 13). OOF её не убирает,
                    а этот сплит — убирает: held-out статьи модель на обучении не видела.

Запуск (все офлайн после warmup):
  смоук:       HF_HUB_OFFLINE=1 uv run python -m scripts.finetune_biencoder_oof --split smoke
  прод-гейт:   HF_HUB_OFFLINE=1 uv run python -m scripts.finetune_biencoder_oof --split queries
  диагностика: HF_HUB_OFFLINE=1 uv run python -m scripts.finetune_biencoder_oof --split articles
"""

from __future__ import annotations

# WSL2 12GB VRAM заметки:
#  - при спилле активаций в системную RAM (batch×seq >VRAM) шаг ~62s/it (PCIe).
#  - PYTORCH_CUDA_ALLOC_CONF=expandable_segments НЕ ставить: на этом WSL2-драйвере
#    даёт "CUDA driver error: device not ready" на шаге 2 (баг expandable_segments).
#  - решение: держать batch/max_len так, чтобы батч влезал в VRAM (batch8@256 = peak 3GB).
import argparse
import tempfile

import numpy as np

from src.config import load_config
from src.data import load_articles, load_calibration
from src.dense import DenseRetriever
from src.fusion import RRFFusion
from src.metrics import (
    map_at_k, map_at_k_bootstrap, map_at_k_bootstrap_paired,
)
from src.predict import build_fusion
from src.preprocess import build_article_docs, preprocess_query


def train_biencoder(model_name, revision, device, anchors, positives, negatives,
                    epochs, lr, batch, seed, max_len):
    """Дообучить SentenceTransformer на триплетах (anchor,positive,negative) через MNRL.

    MNRL = InfoNCE с in-batch negatives + явный hard negative на строку. Префиксы
    (query/passage) уже вшиты в тексты вызывающим — модель видит ровно прод-формат.
    Возвращает обученную модель (in-memory).
    """
    from datasets import Dataset
    from sentence_transformers import (
        SentenceTransformer, SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.sentence_transformer.losses import (
        MultipleNegativesRankingLoss,
    )

    model = SentenceTransformer(model_name, revision=revision, device=device)
    model.max_seq_length = max_len
    ds = Dataset.from_dict(
        {"anchor": anchors, "positive": positives, "negative": negatives}
    )
    with tempfile.TemporaryDirectory() as tmp:
        args = SentenceTransformerTrainingArguments(
            output_dir=tmp, num_train_epochs=epochs, per_device_train_batch_size=batch,
            learning_rate=lr, warmup_ratio=0.1, bf16=True, seed=seed,
            report_to=[], logging_steps=20, save_strategy="no",
            dataloader_drop_last=True,  # ровные батчи — стабильные in-batch negatives
            # fused AdamW: обходит torch._foreach_sqrt, который на WSL2+404M падает
            # "CUDA driver error: device not ready" (foreach multi-tensor баг драйвера).
            optim="adamw_torch_fused",
        )
        SentenceTransformerTrainer(
            model=model, args=args, train_dataset=ds,
            loss=MultipleNegativesRankingLoss(model),
        ).train()
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["smoke", "queries", "articles"], default="smoke")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--nneg", type=int, default=8, help="hard negatives на (query,GT)")
    ap.add_argument("--batch", type=int, default=8, help="триплетов в батче (память WSL 12GB)")
    ap.add_argument("--max_len", type=int, default=256,
                    help="макс. длина при ОБУЧЕНИИ (короче = меньше памяти/быстрее; "
                         "инференс DenseRetriever всё равно 512)")
    ap.add_argument("--fusion", action="store_true",
                    help="также мерить fusion (прод-веса) поверх dense-only")
    args = ap.parse_args()

    cfg = load_config()
    seed = cfg.get("seed", 42)
    d = cfg["dense"]
    dev = d.get("device")
    max_len = int(args.max_len)          # длина ОБУЧЕНИЯ (инференс = 512 в DenseRetriever)
    top_n = int(cfg["fusion"]["top_n"])

    a = load_articles(path=cfg["paths"].get("articles"))
    cal = load_calibration(path=cfg["paths"].get("calibration"))
    docs = build_article_docs(a, cfg)
    q = cal["query_text"].tolist()
    gts = [set(int(x) for x in g) for g in cal["ground_truth"].tolist()]
    nq = len(q)
    qn = [preprocess_query(x) for x in q]

    qpref = d["query_prefix"]
    ppref = d["passage_prefix"]

    # zero-shot фьюжн + dense: baseline И источник позитивов/hard-negs
    fusion, zs_dense = build_fusion(cfg, docs)
    ids = np.asarray(zs_dense.article_ids)
    aid2doc = {int(v): i for i, v in enumerate(ids)}

    zs_score = zs_dense.score_matrix(q)                       # (nq, ndocs) zero-shot dense
    fused = fusion.score_matrix(q)                            # (nq, ndocs) RRF
    fus_top_doc = np.argsort(-fused, axis=1)[:, :top_n]       # (nq, top_n) doc-индексы
    best_pass = zs_dense.best_passage_idx(q)                  # (nq, ndocs) глоб. индекс пассажа

    bm25, char = fusion.retrievers[0], fusion.retrievers[1]
    fw = cfg["fusion"]
    wc = fw["weights"]
    prod_w = [wc["bm25"], wc["char_tfidf"], wc["dense"]]

    def make_triplets(qidx):
        """Триплеты (anchor=query, positive=GT-пассаж, negative=hard-neg-пассаж)."""
        anc, pos, neg = [], [], []
        for qi in qidx:
            gt = gts[qi]
            neg_docs = [dc for dc in fus_top_doc[qi] if int(ids[dc]) not in gt][: args.nneg]
            neg_texts = [ppref + zs_dense.passages_raw[best_pass[qi, dc]] for dc in neg_docs]
            for gaid in gt:
                dc = aid2doc.get(gaid)
                if dc is None:
                    continue
                ptext = ppref + zs_dense.passages_raw[best_pass[qi, dc]]
                for nt in neg_texts:
                    anc.append(qpref + qn[qi])
                    pos.append(ptext)
                    neg.append(nt)
        return anc, pos, neg

    def score_ft(model, qidx):
        """dense-скоры дообученной модели для held-out (|qidx|, ndocs), aligned к ids."""
        ftr = DenseRetriever.__new__(DenseRetriever)
        ftr.model = model
        ftr.query_prefix, ftr.passage_prefix = qpref, ppref
        ftr.batch_size = d["batch_size"]
        ftr.fit(docs)                                        # переэнкодить корпус ft-моделью
        sub = ftr.score_matrix([q[i] for i in qidx])         # (|qidx|, ndocs)
        return ftr, sub

    def dense_preds(score_mat, qidx):
        out = []
        for r, qi in enumerate(qidx):
            out.append([int(ids[i]) for i in np.argsort(-score_mat[r])[:10]])
        return out

    def fusion_preds_ft(ftr, qidx):
        """Fusion с ДООБУЧЕННЫМ dense (прод-веса): [bm25, char, ft_dense]."""
        rr = RRFFusion([bm25, char, ftr], prod_w, fw["rrf_k"], fw.get("rrf_cutoff"))
        sub = rr.score_matrix([q[i] for i in qidx])
        return dense_preds(sub, qidx)

    rng = np.random.default_rng(seed)

    # ---------- SMOKE: один сплит 400/100 ----------
    if args.split == "smoke":
        import time
        perm = rng.permutation(nq)
        dev_q, tr_q = perm[:100], perm[100:]
        anc, pos, neg = make_triplets(tr_q)
        print(f"смоук: train={len(tr_q)} dev={len(dev_q)} триплетов={len(anc)} "
              f"nneg={args.nneg} epochs={args.epochs} lr={args.lr} batch={args.batch}", flush=True)
        t0 = time.time()
        model = train_biencoder(d["model_name"], d["model_revision"], dev,
                                anc, pos, neg, args.epochs, args.lr, args.batch, seed, max_len)
        print(f"обучение done за {time.time()-t0:.0f}s, скоринг…", flush=True)
        ftr, ft_sub = score_ft(model, dev_q)
        gg = [gts[i] for i in dev_q]
        zs_preds = dense_preds(zs_score[dev_q], dev_q)
        ft_preds = dense_preds(ft_sub, dev_q)
        print(f"  dev zero-shot dense-only:  MAP@10 = {map_at_k(zs_preds, gg, 10):.4f}")
        print(f"  dev fine-tuned dense-only: MAP@10 = {map_at_k(ft_preds, gg, 10):.4f}")
        if args.fusion:
            fus_zs = dense_preds(fused[dev_q], dev_q)          # zero-shot fusion (dense внутри)
            fus_ft = fusion_preds_ft(ftr, dev_q)
            print(f"  dev zero-shot fusion:  MAP@10 = {map_at_k(fus_zs, gg, 10):.4f}")
            print(f"  dev fine-tuned fusion: MAP@10 = {map_at_k(fus_ft, gg, 10):.4f}")
        return

    # ---------- ARTICLES: GroupKFold по article_id (диагностика) ----------
    if args.split == "articles":
        gt_articles = sorted(set().union(*[g for g in gts if g]))
        groups = np.array_split(rng.permutation(gt_articles), args.folds)
        ft_dense_oof: dict[int, np.ndarray] = {}
        eval_qs: list[int] = []
        for f in range(args.folds):
            held = set(int(x) for x in groups[f])
            eval_q = [qi for qi in range(nq) if gts[qi] and gts[qi] <= held]
            train_q = [qi for qi in range(nq) if gts[qi] and gts[qi].isdisjoint(held)]
            if not eval_q:
                print(f"fold {f}: eval пуст, скип"); continue
            anc, pos, neg = make_triplets(train_q)
            print(f"fold {f}: held-статей={len(held)} train_q={len(train_q)} "
                  f"eval_q={len(eval_q)} триплетов={len(anc)} → обучение…", flush=True)
            model = train_biencoder(d["model_name"], d["model_revision"], dev,
                                    anc, pos, neg, args.epochs, args.lr, args.batch, seed, max_len)
            _, sub = score_ft(model, eval_q)
            for r, qi in enumerate(eval_q):
                ft_dense_oof[qi] = sub[r]
                eval_qs.append(qi)
            del model
        eval_qs = sorted(set(eval_qs))
        gg = [gts[i] for i in eval_qs]
        zs_preds = dense_preds(zs_score[eval_qs], eval_qs)
        ft_preds = dense_preds(np.stack([ft_dense_oof[i] for i in eval_qs]), eval_qs)
        mz, zlo, zhi = map_at_k_bootstrap(zs_preds, gg, 10, seed=seed)
        mf, flo, fhi = map_at_k_bootstrap(ft_preds, gg, 10, seed=seed)
        dp, dlo, dhi = map_at_k_bootstrap_paired(ft_preds, zs_preds, gg, 10, seed=seed)
        sig = "ЗНАЧИМ" if not (dlo <= 0 <= dhi) else "в CI (шум)"
        print(f"\n=== GroupKFold по article_id (диагностика концентрации), n_eval={len(eval_qs)} ===")
        print(f"  zero-shot dense-only  MAP@10 = {mz:.4f} [{zlo:.4f}, {zhi:.4f}]")
        print(f"  fine-tuned dense-only MAP@10 = {mf:.4f} [{flo:.4f}, {fhi:.4f}]")
        print(f"  paired Δ = {dp:+.4f} [{dlo:+.4f}, {dhi:+.4f}] → {sig}  "
              f"(на СТАТЬЯХ, что модель НЕ видела при обучении)")
        return

    # ---------- QUERIES: query-level 5-fold OOF (прод-гейт) ----------
    perm = rng.permutation(nq)
    folds = np.array_split(perm, args.folds)
    ft_dense = np.zeros_like(zs_score)
    ft_fus_preds: list[list[int]] = [None] * nq          # type: ignore
    for f in range(args.folds):
        test_q = folds[f]
        train_q = np.concatenate([folds[j] for j in range(args.folds) if j != f])
        anc, pos, neg = make_triplets(train_q)
        print(f"fold {f}: train={len(train_q)} триплетов={len(anc)} → обучение…", flush=True)
        model = train_biencoder(d["model_name"], d["model_revision"], dev,
                                anc, pos, neg, args.epochs, args.lr, args.batch, seed, max_len)
        ftr, sub = score_ft(model, test_q)
        for r, qi in enumerate(test_q):
            ft_dense[qi] = sub[r]
        if args.fusion:
            fp = fusion_preds_ft(ftr, test_q)
            for r, qi in enumerate(test_q):
                ft_fus_preds[qi] = fp[r]
        del model

    all_q = np.arange(nq)
    gg = [gts[i] for i in all_q]
    zs_preds = dense_preds(zs_score, all_q)
    ft_preds = dense_preds(ft_dense, all_q)
    mz, zlo, zhi = map_at_k_bootstrap(zs_preds, gg, 10, seed=seed)
    mf, flo, fhi = map_at_k_bootstrap(ft_preds, gg, 10, seed=seed)
    dp, dlo, dhi = map_at_k_bootstrap_paired(ft_preds, zs_preds, gg, 10, seed=seed)
    sig = "ЗНАЧИМ" if not (dlo <= 0 <= dhi) else "в CI (шум)"
    print("\n=== query-level 5-fold OOF (прод-гейт) ===")
    print("[dense-only]")
    print(f"  zero-shot  MAP@10 = {mz:.4f} [{zlo:.4f}, {zhi:.4f}]")
    print(f"  fine-tuned MAP@10 = {mf:.4f} [{flo:.4f}, {fhi:.4f}]")
    print(f"  paired Δ = {dp:+.4f} [{dlo:+.4f}, {dhi:+.4f}] → {sig}")
    if args.fusion:
        fus_zs = dense_preds(fused, all_q)
        mb, blo, bhi = map_at_k_bootstrap(fus_zs, gg, 10, seed=seed)
        mF, Flo, Fhi = map_at_k_bootstrap(ft_fus_preds, gg, 10, seed=seed)
        dpf, dlof, dhif = map_at_k_bootstrap_paired(ft_fus_preds, fus_zs, gg, 10, seed=seed)
        sigf = "ЗНАЧИМ" if not (dlof <= 0 <= dhif) else "в CI (шум)"
        print("[fusion, прод-веса]")
        print(f"  zero-shot  MAP@10 = {mb:.4f} [{blo:.4f}, {bhi:.4f}]")
        print(f"  fine-tuned MAP@10 = {mF:.4f} [{Flo:.4f}, {Fhi:.4f}]")
        print(f"  paired Δ = {dpf:+.4f} [{dlof:+.4f}, {dhif:+.4f}] → {sigf}")


if __name__ == "__main__":
    main()
