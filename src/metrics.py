"""Метрики ранжирования для retrieval-этапа.

MAP@10 — целевая метрика (README §2). Мультилейбл: у запроса может быть
несколько правильных статей, метрика поощряет подъём ВСЕХ в топ.

Формула (README §2):
    AP@10 = (1 / min(|R_q|, 10)) * Σ_i [p_i ∈ R_q] * Precision@i
    MAP@10 = среднее AP@10 по запросам

где i пробегает позиции ранжированного списка (1..k, k ≤ 10),
Precision@i = (# релевантных среди top-i) / i.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Relevant = Sequence[int] | set[int]
Predicted = Sequence[int]


def ap_at_k(predicted: Predicted, relevant: Relevant, k: int = 10) -> float:
    """Average Precision @ k для одного запроса.

    Args:
        predicted: ранжированный список article_id (убывание релевантности).
        relevant: множество правильных article_id (R_q).
        k: отсечка (по умолчанию 10).

    Returns:
        AP@k ∈ [0, 1]. Если relevant пуст — 0.0 (нет чего находить).
    """
    rel_set = set(relevant)
    if not rel_set:
        return 0.0

    hits = 0
    score = 0.0
    seen: set[int] = set()  # дубли в predicted не должны накручивать (AP ∈ [0,1])
    for i, doc in enumerate(predicted[:k], start=1):
        if doc in rel_set and doc not in seen:
            seen.add(doc)
            hits += 1
            score += hits / i  # Precision@i в момент первого попадания

    denom = min(len(rel_set), k)
    return score / denom


def map_at_k(
    predictions: Sequence[Predicted],
    relevants: Sequence[Relevant],
    k: int = 10,
) -> float:
    """Mean Average Precision @ k по набору запросов."""
    if len(predictions) != len(relevants):
        raise ValueError(
            f"predictions ({len(predictions)}) и relevants ({len(relevants)}) "
            "разной длины"
        )
    if not predictions:
        return 0.0
    return float(
        np.mean([ap_at_k(p, r, k) for p, r in zip(predictions, relevants)])
    )


def recall_at_k(predicted: Predicted, relevant: Relevant, k: int = 10) -> float:
    """Recall @ k для одного запроса: доля R_q, попавшая в top-k.

    Нужен для оценки потолка кандидатов (reranker не поднимет то,
    чего нет в кандидатах).
    """
    rel_set = set(relevant)
    if not rel_set:
        return 0.0
    found = len({doc for doc in predicted[:k] if doc in rel_set})  # дедуп: recall ∈ [0,1]
    return found / len(rel_set)


def mean_recall_at_k(
    predictions: Sequence[Predicted],
    relevants: Sequence[Relevant],
    k: int = 10,
) -> float:
    """Средний Recall@k по набору запросов."""
    if len(predictions) != len(relevants):
        raise ValueError(
            f"predictions ({len(predictions)}) и relevants ({len(relevants)}) "
            "разной длины"
        )
    if not predictions:
        return 0.0
    return float(
        np.mean([recall_at_k(p, r, k) for p, r in zip(predictions, relevants)])
    )


def map_at_k_bootstrap(
    predictions: Sequence[Predicted],
    relevants: Sequence[Relevant],
    k: int = 10,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap доверительный интервал для MAP@k (ресэмпл по запросам).

    На 500 запросах прирост +0.003 может быть шумом — интервал спасает
    от тюнинга по шуму (важно при бюджете в 7 попыток).

    Returns:
        (point_estimate, ci_low, ci_high). CI — перцентильный.
    """
    if len(predictions) != len(relevants):
        raise ValueError("predictions и relevants разной длины")
    n = len(predictions)
    if n == 0:
        return 0.0, 0.0, 0.0

    # Per-query AP считаем один раз, дальше ресэмплим индексы.
    aps = np.array(
        [ap_at_k(p, r, k) for p, r in zip(predictions, relevants)],
        dtype=float,
    )
    point = float(aps.mean())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = aps[idx].mean(axis=1)

    alpha = (1.0 - ci) / 2.0
    lo = float(np.quantile(boot_means, alpha))
    hi = float(np.quantile(boot_means, 1.0 - alpha))
    return point, lo, hi


def map_at_k_bootstrap_paired(
    preds_a: Sequence[Predicted],
    preds_b: Sequence[Predicted],
    relevants: Sequence[Relevant],
    k: int = 10,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired bootstrap разности MAP@k двух систем на ОДНИХ запросах.

    Для сравнения систем нужен CI парной разности Δ_i = AP_a(i) − AP_b(i), а не
    пересечение двух независимых MAP-интервалов (системы оценены на тех же запросах,
    ошибки скоррелированы — независимые CI переоценивают неопределённость разности).

    Returns:
        (delta_point, ci_low, ci_high). Δ значим ⇔ 0 вне [lo, hi].
    """
    n = len(relevants)
    if not (len(preds_a) == len(preds_b) == n):
        raise ValueError("preds_a, preds_b, relevants разной длины")
    if n == 0:
        return 0.0, 0.0, 0.0

    da = np.array([ap_at_k(p, r, k) for p, r in zip(preds_a, relevants)], dtype=float)
    db = np.array([ap_at_k(p, r, k) for p, r in zip(preds_b, relevants)], dtype=float)
    delta = da - db
    point = float(delta.mean())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = delta[idx].mean(axis=1)

    alpha = (1.0 - ci) / 2.0
    lo = float(np.quantile(boot, alpha))
    hi = float(np.quantile(boot, 1.0 - alpha))
    return point, lo, hi
