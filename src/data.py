"""Data loading helpers."""
import os
import pandas as pd


def load_csv(path):
    """Load the spam csv. expects columns label,text."""
    if not os.path.exists(path):
        raise IOError("not found: " + path)
    df = pd.read_csv(path, encoding="utf-8")
    df = df.dropna(subset=["text"])
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df = df[df["label"].isin(["spam", "ham"])]
    df["y"] = (df["label"] == "spam").astype(int)
    df = df.reset_index(drop=True)
    return df
