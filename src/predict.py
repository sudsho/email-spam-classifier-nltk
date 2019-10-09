"""Inference helpers."""
import joblib
from src.preprocess import preprocess


_VEC = None
_CLF = None


def load(vectorizer_path, classifier_path):
    global _VEC, _CLF
    _VEC = joblib.load(vectorizer_path)
    _CLF = joblib.load(classifier_path)


def predict_one(text):
    if _VEC is None or _CLF is None:
        raise RuntimeError("model not loaded; call load() first")
    cleaned = preprocess(text)
    X = _VEC.transform([cleaned])
    proba = float(_CLF.predict_proba(X)[0, 1])
    label = "spam" if proba >= 0.5 else "ham"
    return label, proba
