"""Фаза 8: сборка финального пайплайна на test.f → answer.csv.

Одна команда собирает `answer.csv` (`query_id,answer`, до 10 article_id через пробел,
по убыванию релевантности). Пайплайн = RRF-фьюжн (bm25 + char-TFIDF + dense) плюс
CE-blend, если `rerank.enabled` (режим `blend`, Фаза 7). Иначе — чистый фьюжн.

Запуск: HF_HUB_OFFLINE=1 uv run python -m src.predict
Валидация готового файла: uv run python -m src.predict --validate-only
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from .bge_m3 import BGEM3Retriever, build_bge_branches
from .config import load_config
from .data import load_articles, load_test
from .dense import DenseRetriever
from .fusion import RRFFusion
from .lexical import BM25Retriever, CharTfidfRetriever
from .preprocess import build_article_docs
from .rerank import CrossEncoderReranker, ce_blend_predict, ce_materials


def build_fusion(cfg, docs) -> tuple[RRFFusion, DenseRetriever]:
    """Собрать RRF-фьюжн (bm25 + char-TFIDF + dense [+ bge-m3 dense/sparse/colbert]).

    Dense (RoSBERTa) отдаётся отдельно — нужен reranker'у для выбора лучшего чанка.
    Ветки bge подключаются при `bge_m3.enabled` (Фаза 10-improve)."""
    lex = cfg["lexical"]; bm = lex["bm25"]; ct = lex["char_tfidf"]; d = cfg["dense"]
    f = cfg["fusion"]; wc = f["weights"]
    bm25 = BM25Retriever(bm["k1"], bm["b"], bm["title_boost"]).fit(docs)
    char = CharTfidfRetriever(tuple(ct["ngram_range"]), ct["analyzer"]).fit(docs)
    dense = DenseRetriever(
        d["model_name"], d["model_revision"], d["query_prefix"],
        d["passage_prefix"], d["batch_size"], device=d.get("device"),
    ).fit(docs)
    retrievers = [bm25, char, dense]
    w = [wc["bm25"], wc["char_tfidf"], wc["dense"]]

    bge_cfg = cfg.get("bge_m3", {})
    if bge_cfg.get("enabled"):
        bge = BGEM3Retriever(
            bge_cfg["model_name"], bge_cfg.get("model_revision"),
            device=d.get("device"), batch_size=bge_cfg.get("batch_size", 8),
            doc_max_length=bge_cfg.get("doc_max_length", 4096),
            query_max_length=bge_cfg.get("query_max_length", 256),
            use_colbert=bge_cfg.get("use_colbert", True),
        ).fit(docs)
        for br in build_bge_branches(bge):
            retrievers.append(br)
            w.append(wc[br.key])

    fusion = RRFFusion(retrievers, w, f["rrf_k"], f.get("rrf_cutoff"))
    return fusion, dense


def rank_fusion(fusion: RRFFusion, queries: list[str], k: int) -> list[list[int]]:
    """Чистый фьюжн: top-k article_id по RRF-скору."""
    fused = fusion.score_matrix(queries)
    ids = fusion.article_ids
    order = np.argsort(-fused, axis=1)[:, :k]
    return [[int(ids[i]) for i in row] for row in order]


def predict(cfg, docs, queries: list[str]) -> list[list[int]]:
    """Финальные предсказания под конфиг: CE-blend если rerank.enabled, иначе фьюжн."""
    f = cfg["fusion"]; rr = cfg["rerank"]
    final_k = rr.get("final_k", 10)
    fusion, dense = build_fusion(cfg, docs)

    if not rr.get("enabled", False):
        return rank_fusion(fusion, queries, final_k)

    mode = rr.get("mode", "blend")
    if mode == "ltr":
        from .ltr import ltr_predict
        return ltr_predict(cfg, docs, queries, fusion, dense, final_k)
    if mode == "labelprop":
        from .label_prop import label_prop_predict
        lp = cfg.get("label_prop", {})
        return label_prop_predict(
            cfg, docs, queries, fusion, dense, final_k,
            mu=lp.get("mu", 0.4), k=lp.get("k", 10), temp=lp.get("temp", 2.0),
            beta=lp.get("beta", 1.0), alpha=lp.get("alpha", 1.0),
        )
    if mode != "blend":
        raise ValueError(f"rerank.mode={mode!r} не поддержан predict (blend|ltr|labelprop)")

    ids = np.array([dd.article_id for dd in docs])
    ce = CrossEncoderReranker(
        rr["model_name"], rr.get("model_revision"),
        batch_size=rr.get("batch_size", 64), device=cfg["dense"].get("device"),
        max_length=rr.get("max_length", 512),
    )
    top_idx, fus_top, ce_top = ce_materials(fusion, dense, ce, queries, top_n=f["top_n"])
    return ce_blend_predict(ids, top_idx, fus_top, ce_top, rr["blend_lambda"], final_k)


def build_answer_df(query_ids: list[int], preds: list[list[int]]) -> pd.DataFrame:
    """DataFrame из двух колонок: query_id, answer (id через пробел)."""
    rows = [
        {"query_id": qid, "answer": " ".join(str(a) for a in pr)}
        for qid, pr in zip(query_ids, preds)
    ]
    return pd.DataFrame(rows, columns=["query_id", "answer"])


def validate_answer(
    df: pd.DataFrame, expected_qids: set[int], article_ids: set[int], k: int = 10
) -> list[str]:
    """Проверить answer.csv по правилам задания. Возвращает список нарушений (пуст = ок)."""
    errs: list[str] = []
    if list(df.columns) != ["query_id", "answer"]:
        errs.append(f"колонки {list(df.columns)} != ['query_id','answer']")
        return errs

    qids = df["query_id"].tolist()
    if len(qids) != len(set(qids)):
        errs.append("дубли строк query_id")
    got = set(qids)
    if got != expected_qids:
        miss = expected_qids - got; extra = got - expected_qids
        if miss:
            errs.append(f"пропущено {len(miss)} query_id (напр. {sorted(miss)[:3]})")
        if extra:
            errs.append(f"лишние {len(extra)} query_id (напр. {sorted(extra)[:3]})")

    for _, row in df.iterrows():
        raw = row["answer"]
        if not isinstance(raw, str) or not raw.strip():
            errs.append(f"q{row['query_id']}: пустой answer")
            continue
        try:
            ans = [int(x) for x in raw.split()]
        except ValueError:
            errs.append(f"q{row['query_id']}: answer не парсится в int")
            continue
        if len(ans) > k:
            errs.append(f"q{row['query_id']}: {len(ans)} id > {k}")
        if len(ans) != len(set(ans)):
            errs.append(f"q{row['query_id']}: повтор id в ответе")
        bad = [a for a in ans if a not in article_ids]
        if bad:
            errs.append(f"q{row['query_id']}: id вне articles.f: {bad[:3]}")
    return errs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--mode", default=None, choices=["blend", "ltr", "labelprop"],
                   help="override rerank.mode (blend=сабмит #1, ltr, labelprop=marginal-free)")
    p.add_argument("--out", default=None, help="override paths.answer_out")
    p.add_argument("--validate-only", action="store_true",
                   help="только проверить существующий answer.csv, без инференса")
    args = p.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    if args.mode:
        cfg["rerank"]["mode"] = args.mode
    paths = cfg["paths"]
    out_path = args.out or paths["answer_out"]
    a = load_articles(path=paths.get("articles"))
    test = load_test(path=paths.get("test"))
    article_ids = set(int(x) for x in a["article_id"].tolist())
    expected = set(int(x) for x in test["query_id"].tolist())
    k = cfg["rerank"].get("final_k", 10)

    if args.validate_only:
        df = pd.read_csv(out_path)
        _report(validate_answer(df, expected, article_ids, k), out_path)
        return

    docs = build_article_docs(a, cfg)
    q = test["query_text"].tolist()
    qids = [int(x) for x in test["query_id"].tolist()]

    t = time.time()
    preds = predict(cfg, docs, q)
    print("inference %.1fs (%d запросов)" % (time.time() - t, len(q)))

    df = build_answer_df(qids, preds)
    df.to_csv(out_path, index=False)
    print("записал %s (%d строк)" % (out_path, len(df)))
    _report(validate_answer(df, expected, article_ids, k), out_path)


def _report(errs: list[str], path: str) -> None:
    if errs:
        print("ВАЛИДАЦИЯ ПРОВАЛЕНА (%d):" % len(errs))
        for e in errs[:20]:
            print("  -", e)
        raise SystemExit(1)
    print("валидация OK: %s" % path)


if __name__ == "__main__":
    main()
