"""End to end test: train a tiny model on the sample csv and call predict."""
import os
import tempfile
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

from src import predict
from src.preprocess import preprocess_batch
from src.data import load_csv


def _train_tiny_model(tmp_dir):
    df = load_csv("data/spam.csv")
    texts = preprocess_batch(df["text"].tolist())
    y = df["y"].values
    vec = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), min_df=1)
    X = vec.fit_transform(texts)
    clf = MultinomialNB(alpha=0.1)
    clf.fit(X, y)
    vp = os.path.join(tmp_dir, "v.joblib")
    cp = os.path.join(tmp_dir, "c.joblib")
    joblib.dump(vec, vp)
    joblib.dump(clf, cp)
    return vp, cp


def test_predict_returns_label_and_proba():
    with tempfile.TemporaryDirectory() as d:
        vp, cp = _train_tiny_model(d)
        predict.load(vp, cp)
        label, proba = predict.predict_one("Free entry to win a prize, call now!")
        assert label in ("spam", "ham")
        assert 0.0 <= proba <= 1.0


def test_predict_obvious_spam_likely_spam():
    with tempfile.TemporaryDirectory() as d:
        vp, cp = _train_tiny_model(d)
        predict.load(vp, cp)
        _, p_spam = predict.predict_one(
            "WINNER! You have won a prize. Call 09061701461 to claim now!"
        )
        _, p_ham = predict.predict_one("hey what time should we meet for lunch")
        assert p_spam > p_ham
