"""Тесты сборки answer.csv и валидатора формата (Фаза 8)."""

from src.predict import build_answer_df, validate_answer

ARTS = {10, 11, 12, 13}
QIDS = {1, 2, 3}


def _df(qids, preds):
    return build_answer_df(qids, preds)


def test_build_answer_df_format():
    df = _df([1, 2], [[10, 11], [12]])
    assert list(df.columns) == ["query_id", "answer"]
    assert df.iloc[0]["answer"] == "10 11"
    assert df.iloc[1]["answer"] == "12"


def test_valid_answer_passes():
    df = _df([1, 2, 3], [[10, 11], [12], [13]])
    assert validate_answer(df, QIDS, ARTS) == []


def test_missing_qid():
    df = _df([1, 2], [[10], [11]])
    errs = validate_answer(df, QIDS, ARTS)
    assert any("пропущено" in e for e in errs)


def test_extra_qid():
    df = _df([1, 2, 3, 4], [[10], [11], [12], [13]])
    errs = validate_answer(df, QIDS, ARTS)
    assert any("лишние" in e for e in errs)


def test_duplicate_row():
    df = _df([1, 1, 3], [[10], [11], [12]])
    errs = validate_answer(df, QIDS, ARTS)
    assert any("дубли строк" in e for e in errs)


def test_repeat_id_in_answer():
    df = _df([1, 2, 3], [[10, 10], [11], [12]])
    errs = validate_answer(df, QIDS, ARTS)
    assert any("повтор id" in e for e in errs)


def test_id_not_in_articles():
    df = _df([1, 2, 3], [[99], [11], [12]])
    errs = validate_answer(df, QIDS, ARTS)
    assert any("вне articles" in e for e in errs)


def test_too_many_ids():
    df = _df([1, 2, 3], [list(range(10, 13)) * 4, [11], [12]])
    errs = validate_answer(df, QIDS, ARTS, k=10)
    assert any("> 10" in e for e in errs)


def test_empty_answer():
    df = _df([1, 2, 3], [[], [11], [12]])
    errs = validate_answer(df, QIDS, ARTS)
    assert any("пустой answer" in e for e in errs)
