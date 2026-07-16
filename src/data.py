"""Загрузка articles/calibration/test из candidate_public/candidate_data."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "candidate_public" / "candidate_data"


def load_articles(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """article_id, title, body (dirty HTML)."""
    return pd.read_feather(data_dir / "articles.f")


def load_calibration(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """query_id, query_text, ground_truth (list[int] после парсинга)."""
    df = pd.read_feather(data_dir / "calibration.f")
    df["ground_truth"] = df["ground_truth"].apply(_parse_ground_truth)
    return df


def load_test(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """query_id, query_text."""
    return pd.read_feather(data_dir / "test.f")


def _parse_ground_truth(raw: str) -> list[int]:
    return [int(x) for x in raw.split()]
