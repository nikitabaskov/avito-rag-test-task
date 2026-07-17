"""Юнит-тесты метрик (README §2). Ручные кейсы с посчитанными значениями."""

import math

import pytest

from src.metrics import (
    ap_at_k,
    map_at_k,
    map_at_k_bootstrap,
    map_at_k_bootstrap_paired,
    mean_recall_at_k,
    recall_at_k,
)

# ------------------------- ap_at_k -------------------------


def test_ap_single_relevant_at_pos1():
    # Релевант на позиции 1: Precision@1 = 1, denom = 1 -> AP = 1.0
    assert ap_at_k([10, 20, 30], {10}, k=10) == pytest.approx(1.0)


def test_ap_single_relevant_at_pos3():
    # Релевант на позиции 3: 1/3, denom = 1 -> AP = 1/3
    assert ap_at_k([20, 30, 10, 40], {10}, k=10) == pytest.approx(1 / 3)


def test_ap_single_relevant_out_of_topk():
    # Релевант вне top-k (k=3) -> AP = 0
    assert ap_at_k([1, 2, 3], {10}, k=3) == pytest.approx(0.0)


def test_ap_relevant_just_beyond_k():
    # Релевант на позиции 12, k=10 -> не засчитан
    pred = list(range(1, 16))  # 1..15, релевант id=12 на позиции 12
    assert ap_at_k(pred, {12}, k=10) == pytest.approx(0.0)


def test_ap_two_relevant_pos1_and_pos3():
    # pos1: 1/1=1.0 ; pos3: 2/3 ; sum=1.6667 ; denom=2 -> 0.8333
    assert ap_at_k([10, 20, 30, 40], {10, 30}, k=10) == pytest.approx(5 / 6)


def test_ap_two_relevant_pos2_and_pos4():
    # pos2: 1/2 ; pos4: 2/4 ; sum=1.0 ; denom=2 -> 0.5
    assert ap_at_k([1, 10, 2, 20], {10, 20}, k=10) == pytest.approx(0.5)


def test_ap_more_than_k_relevant_perfect_top10():
    # |R_q|=12, все top-10 релевантны: sum = Σ i/i = 10, denom=min(12,10)=10 -> 1.0
    rel = set(range(100, 112))  # 12 релевантных
    pred = list(range(100, 110))  # первые 10 из них
    assert ap_at_k(pred, rel, k=10) == pytest.approx(1.0)


def test_ap_empty_prediction():
    assert ap_at_k([], {10}, k=10) == pytest.approx(0.0)


def test_ap_empty_relevant():
    # Нет чего находить -> 0.0 по нашей конвенции
    assert ap_at_k([10, 20], set(), k=10) == pytest.approx(0.0)


def test_ap_ignores_duplicates_beyond_first_hit():
    # Дубли в pred НЕ должны накручивать (реальный answer.csv их не содержит,
    # но метрика — измерительный прибор, обязана держать AP ∈ [0,1]).
    # Без дедупа: pos1 1/1 + pos2 2/2 = 2, denom=1 -> 2.0. С дедупом -> 1.0.
    assert ap_at_k([10, 10], {10}, k=10) == pytest.approx(1.0)


def test_ap_duplicate_relevant_mid_list():
    # Второй релевант 30 на позиции 4; дубль 10 на позиции 3 не создаёт новый hit.
    # pos1(10): 1/1 ; pos4(30): 2/4 ; sum=1.5 ; denom=2 -> 0.75
    assert ap_at_k([10, 20, 10, 30], {10, 30}, k=10) == pytest.approx(0.75)


def test_recall_ignores_duplicates():
    # Дубль релеванта не должен давать recall > 1.
    assert recall_at_k([10, 10], {10}, k=10) == pytest.approx(1.0)
    assert recall_at_k([10, 10, 20], {10, 20}, k=10) == pytest.approx(1.0)


def test_ap_k_truncation():
    # k=2 обрезает список: релевант на позиции 3 не считается
    assert ap_at_k([1, 2, 10], {10}, k=2) == pytest.approx(0.0)


def test_ap_task_example_perfect():
    # Пример из задания: GT={1909,4396}, идеальный топ -> AP=1.0
    pred = [1909, 4396, 4403, 2693, 4433, 2408, 4219, 4218, 4217, 4216]
    assert ap_at_k(pred, {1909, 4396}, k=10) == pytest.approx(1.0)


# ------------------------- map_at_k -------------------------


def test_map_averages_queries():
    preds = [[10, 20], [20, 10]]
    rels = [{10}, {10}]
    # q1 AP=1.0 ; q2: релевант на позиции 2 -> 1/2 ; mean=0.75
    assert map_at_k(preds, rels, k=10) == pytest.approx(0.75)


def test_map_empty_set():
    assert map_at_k([], [], k=10) == pytest.approx(0.0)


def test_map_length_mismatch_raises():
    with pytest.raises(ValueError):
        map_at_k([[1]], [{1}, {2}], k=10)


# ------------------------- recall_at_k -------------------------


def test_recall_partial():
    assert recall_at_k([10, 20, 30], {10, 40}, k=3) == pytest.approx(0.5)


def test_recall_full():
    assert recall_at_k([10, 20], {10, 20}, k=10) == pytest.approx(1.0)


def test_recall_truncation():
    # k=1: только 10 в топе, из {10,20} найден 1 -> 0.5
    assert recall_at_k([10, 20], {10, 20}, k=1) == pytest.approx(0.5)


def test_recall_empty_relevant():
    assert recall_at_k([10], set(), k=10) == pytest.approx(0.0)


def test_mean_recall():
    preds = [[10, 20], [30, 40]]
    rels = [{10}, {40}]
    # q1: 1.0 ; q2: 40 на позиции 2, k=10 -> 1.0 ; mean=1.0
    assert mean_recall_at_k(preds, rels, k=10) == pytest.approx(1.0)


# ------------------------- bootstrap CI -------------------------


def test_bootstrap_point_matches_map():
    preds = [[10, 20], [20, 10], [30, 40], [10, 99]]
    rels = [{10}, {10}, {30}, {10}]
    point, lo, hi = map_at_k_bootstrap(preds, rels, k=10, n_boot=500, seed=1)
    assert point == pytest.approx(map_at_k(preds, rels, k=10))
    assert lo <= point <= hi
    assert 0.0 <= lo <= hi <= 1.0


def test_bootstrap_deterministic_with_seed():
    preds = [[10], [20], [10]]
    rels = [{10}, {10}, {10}]
    a = map_at_k_bootstrap(preds, rels, seed=42, n_boot=300)
    b = map_at_k_bootstrap(preds, rels, seed=42, n_boot=300)
    assert a == b


def test_bootstrap_empty():
    assert map_at_k_bootstrap([], [], k=10) == (0.0, 0.0, 0.0)


def test_bootstrap_zero_width_when_all_equal():
    # Все AP одинаковы -> CI вырожден в точку
    preds = [[10], [10], [10]]
    rels = [{10}, {10}, {10}]
    point, lo, hi = map_at_k_bootstrap(preds, rels, n_boot=200, seed=7)
    assert point == pytest.approx(1.0)
    assert lo == pytest.approx(1.0)
    assert hi == pytest.approx(1.0)


def test_bootstrap_paired_point_is_map_delta():
    # Δ точка == MAP(a) − MAP(b)
    a = [[10, 20], [10, 20], [30, 40]]
    b = [[20, 10], [10, 20], [40, 30]]
    rels = [{10}, {10}, {30}]
    point, lo, hi = map_at_k_bootstrap_paired(a, b, rels, n_boot=500, seed=1)
    assert point == pytest.approx(map_at_k(a, rels, 10) - map_at_k(b, rels, 10))
    assert lo <= point <= hi


def test_bootstrap_paired_identical_zero():
    # Одинаковые системы → Δ=0, CI вырожден в 0
    a = [[10, 20], [30, 40]]
    rels = [{10}, {30}]
    point, lo, hi = map_at_k_bootstrap_paired(a, a, rels, n_boot=300, seed=3)
    assert point == pytest.approx(0.0)
    assert lo == pytest.approx(0.0) and hi == pytest.approx(0.0)


def test_bootstrap_paired_length_mismatch():
    with pytest.raises(ValueError):
        map_at_k_bootstrap_paired([[1]], [[1]], [{1}, {2}])


def test_math_import_used():
    # Sanity: денежные проверки не полагаются на float-грязь
    assert math.isclose(ap_at_k([10, 20, 30, 40], {10, 30}), 5 / 6)
