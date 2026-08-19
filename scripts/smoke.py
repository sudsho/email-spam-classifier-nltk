"""Offline smoke test for the spam / ham classifier.

Runs the whole pipeline end to end with NO network access:

    1. train a TF-IDF + Naive Bayes model on the bundled data/spam.csv
    2. print accuracy / precision / recall / f1 on a held out split
    3. exercise the direct predict path (src.predict.predict_one)
    4. exercise the HTTP predict path (Flask test client, POST /predict)
    5. assert obvious spam is labelled spam and obvious ham is labelled ham

Every nltk.download call is neutralised before anything is imported, so the
run can never reach the network. If the nltk corpora are not present the
preprocessing falls back to a bundled stopword list and a whitespace
tokenizer (see src/preprocess.py), so the smoke still passes fully offline.

Usage:
    python -m scripts.smoke
    python scripts/smoke.py
"""
import os
import sys

# make the repo root importable when run as `python scripts/smoke.py`
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# -- offline guard -----------------------------------------------------------
# Neutralise nltk.download so the smoke can never hit the network, even if a
# corpus turns out to be missing. preprocess.py already falls back to a small
# built in stopword list and .split() tokenisation when corpora are absent.
try:
    import nltk

    def _blocked_download(*_args, **_kwargs):
        print("[smoke] nltk.download blocked (offline); using fallbacks if needed")
        return False

    nltk.download = _blocked_download
except Exception:
    pass  # nltk not installed at all -> preprocess uses its fallbacks
# ---------------------------------------------------------------------------

from src.config import load as load_config
from src.data import load_csv
from src.preprocess import preprocess_batch
from src.vectorize import build_vectorizer
from src.model import build_model
from src.evaluate import evaluate, print_report

from sklearn.model_selection import train_test_split
import joblib


SPAM_SAMPLES = [
    "WINNER!! You have won a 900 prize reward! To claim call 09061701461 now",
    "Free entry in 2 a wkly comp to win FA Cup tkts, text FA to 87121 now",
]
HAM_SAMPLES = [
    "hey what time should we meet for lunch tomorrow",
    "ok i am on the way home now see you soon",
]


def train_and_save(config_path="configs/default.yaml"):
    cfg = load_config(config_path)

    df = load_csv(cfg["data"]["csv_path"])
    print("[smoke] loaded {} rows, spam pct {:.3f}".format(len(df), df["y"].mean()))

    pp = cfg.get("preprocess", {})
    texts = preprocess_batch(
        df["text"].tolist(),
        remove_stopwords=pp.get("remove_stopwords", True),
        lemmatize=pp.get("lemmatize", True),
        min_token_len=pp.get("min_token_len", 2),
    )
    y = df["y"].values

    X_tr_txt, X_te_txt, y_tr, y_te = train_test_split(
        texts, y,
        test_size=cfg["data"].get("test_size", 0.2),
        random_state=cfg["data"].get("random_state", 42),
        stratify=y,
    )

    vec = build_vectorizer(**cfg.get("vectorizer", {}))
    X_tr = vec.fit_transform(X_tr_txt)
    X_te = vec.transform(X_te_txt)

    model = build_model(**cfg.get("model", {"model_type": "multinomial_nb"}))
    model.fit(X_tr, y_tr)

    metrics = evaluate(y_te, model.predict(X_te))
    print("\n[smoke] held-out metrics")
    print_report(metrics)

    out_dir = cfg["paths"]["model_dir"]
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    joblib.dump(vec, cfg["paths"]["vectorizer_file"])
    joblib.dump(model, cfg["paths"]["classifier_file"])
    return cfg, metrics


def check_direct_predict(cfg):
    from src import predict

    predict.load(cfg["paths"]["vectorizer_file"], cfg["paths"]["classifier_file"])

    print("\n[smoke] direct predict path")
    for msg in SPAM_SAMPLES:
        label, proba = predict.predict_one(msg)
        print("  {:>4}  p_spam={:.3f}  {}".format(label, proba, msg[:48]))
        assert label == "spam", "expected spam for: {}".format(msg)
    for msg in HAM_SAMPLES:
        label, proba = predict.predict_one(msg)
        print("  {:>4}  p_spam={:.3f}  {}".format(label, proba, msg[:48]))
        assert label == "ham", "expected ham for: {}".format(msg)


def check_http_predict(cfg):
    os.environ["SPAM_VECTORIZER"] = cfg["paths"]["vectorizer_file"]
    os.environ["SPAM_CLASSIFIER"] = cfg["paths"]["classifier_file"]

    import app as flask_app

    client = flask_app.app.test_client()

    print("\n[smoke] HTTP predict path (Flask test client)")
    r = client.get("/health")
    assert r.status_code == 200 and r.get_json()["status"] == "ok", "health check failed"
    print("  GET /health -> {}".format(r.get_json()))

    r = client.post("/predict", json={"text": SPAM_SAMPLES[0]})
    body = r.get_json()
    print("  POST /predict (spam) -> {}".format(body))
    assert r.status_code == 200 and body["label"] == "spam", "http spam check failed"

    r = client.post("/predict", json={"text": HAM_SAMPLES[0]})
    body = r.get_json()
    print("  POST /predict (ham)  -> {}".format(body))
    assert r.status_code == 200 and body["label"] == "ham", "http ham check failed"


def main():
    print("=" * 60)
    print("spam classifier :: offline smoke")
    print("=" * 60)
    cfg, metrics = train_and_save()
    check_direct_predict(cfg)
    check_http_predict(cfg)
    print("\nSMOKE OK (accuracy={:.4f}, precision={:.4f}, recall={:.4f})".format(
        metrics["accuracy"], metrics["precision_spam"], metrics["recall_spam"]))


if __name__ == "__main__":
    main()
