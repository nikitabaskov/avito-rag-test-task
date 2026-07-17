"""Первый запуск: скачать пиннутые ревизии моделей в локальный HF-кэш (нужна сеть).

`make predict`/`make evaluate` форсят `HF_HUB_OFFLINE=1` и на чистой машине упадут
«модель не найдена». Этот скрипт грузит модели ОНЛАЙН (dense + reranker [+ bge-m3
если `bge_m3.enabled`]) ровно тех ревизий, что в конфиге, — один раз, потом офлайн.

Запуск: uv run python -m src.warmup  (или make warmup). Инференс не считаем — только
инстанцируем модели, чтобы триггернуть snapshot_download пиннутого коммита.
"""

from __future__ import annotations

from .config import load_config
from .dense import DenseRetriever
from .rerank import CrossEncoderReranker


def main() -> None:
    cfg = load_config()
    d = cfg["dense"]
    rr = cfg["rerank"]

    print("warmup dense:", d["model_name"], d["model_revision"])
    DenseRetriever(
        d["model_name"], d["model_revision"], d["query_prefix"],
        d["passage_prefix"], d["batch_size"], device=d.get("device"),
    )

    print("warmup reranker:", rr["model_name"], rr.get("model_revision"))
    CrossEncoderReranker(
        rr["model_name"], rr.get("model_revision"),
        batch_size=rr.get("batch_size", 64), device=rr.get("device"),
        max_length=rr.get("max_length", 512),
    )

    bge = cfg.get("bge_m3", {})
    if bge.get("enabled"):
        from .bge_m3 import BGEM3Retriever

        print("warmup bge-m3:", bge["model_name"], bge.get("model_revision"))
        BGEM3Retriever(
            bge["model_name"], bge.get("model_revision"),
            device=d.get("device"), batch_size=bge.get("batch_size", 8),
            doc_max_length=bge.get("doc_max_length", 4096),
            query_max_length=bge.get("query_max_length", 256),
            use_colbert=bge.get("use_colbert", True),
        )

    print("warmup done — модели в кэше, дальше можно офлайн (make predict).")


if __name__ == "__main__":
    main()
