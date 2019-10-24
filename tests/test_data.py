"""Smoke test for data loader."""
from src.data import load_csv


def test_load_csv_basic():
    df = load_csv("data/spam.csv")
    assert len(df) > 0
    assert set(df.columns).issuperset({"label", "text", "y"})
    assert set(df["label"].unique()).issubset({"ham", "spam"})


def test_y_is_binary():
    df = load_csv("data/spam.csv")
    assert set(df["y"].unique()).issubset({0, 1})
