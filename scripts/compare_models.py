"""Quick MNB vs Logistic Regression comparison.

Usage:
    python -m scripts.compare_models
"""
import logging

from sklearn.model_selection import train_test_split

from src.config import load as load_config
from src.data import load_csv
from src.preprocess import preprocess_batch
from src.vectorize import build_vectorizer
from src.evaluate import evaluate
from src.model import build_model


logging.basicConfig(level=logging.INFO)


def run():
    cfg = load_config("configs/default.yaml")

    df = load_csv(cfg["data"]["csv_path"])
    texts = preprocess_batch(df["text"].tolist())
    y = df["y"].values

    Xtr_t, Xte_t, ytr, yte = train_test_split(
        texts, y, test_size=0.2, random_state=42, stratify=y
    )

    vec = build_vectorizer(**cfg.get("vectorizer", {}))
    Xtr = vec.fit_transform(Xtr_t)
    Xte = vec.transform(Xte_t)

    print("\n=== MultinomialNB ===")
    nb = build_model(model_type="multinomial_nb", alpha=0.1)
    nb.fit(Xtr, ytr)
    m1 = evaluate(yte, nb.predict(Xte))
    for k in ("accuracy", "precision_spam", "recall_spam", "f1_spam"):
        print("  {} = {:.4f}".format(k, m1[k]))

    print("\n=== LogisticRegression ===")
    lr = build_model(model_type="logreg", logreg_c=1.0)
    lr.fit(Xtr, ytr)
    m2 = evaluate(yte, lr.predict(Xte))
    for k in ("accuracy", "precision_spam", "recall_spam", "f1_spam"):
        print("  {} = {:.4f}".format(k, m2[k]))


if __name__ == "__main__":
    run()
