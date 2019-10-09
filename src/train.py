"""Train spam classifier."""
import argparse
import os
import logging

import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from src.config import load as load_config
from src.data import load_csv
from src.preprocess import preprocess_batch
from src.vectorize import build_vectorizer
from src.model import build_model


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main(config_path):
    cfg = load_config(config_path)

    log.info("loading data")
    df = load_csv(cfg["data"]["csv_path"])
    log.info("rows: %d, spam pct: %.3f", len(df), df["y"].mean())

    log.info("preprocessing")
    pp = cfg.get("preprocess", {})
    texts = preprocess_batch(
        df["text"].tolist(),
        remove_stopwords=pp.get("remove_stopwords", True),
        lemmatize=pp.get("lemmatize", True),
        min_token_len=pp.get("min_token_len", 2),
    )
    y = df["y"].values

    X_train_txt, X_test_txt, y_train, y_test = train_test_split(
        texts, y,
        test_size=cfg["data"].get("test_size", 0.2),
        random_state=cfg["data"].get("random_state", 42),
        stratify=y,
    )

    log.info("building vectorizer")
    vec = build_vectorizer(**cfg.get("vectorizer", {}))
    X_train = vec.fit_transform(X_train_txt)
    X_test = vec.transform(X_test_txt)

    log.info("training model")
    model = build_model(**cfg.get("model", {"model_type": "multinomial_nb"}))
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print(classification_report(y_test, preds, target_names=["ham", "spam"]))

    out_dir = cfg["paths"]["model_dir"]
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    joblib.dump(vec, cfg["paths"]["vectorizer_file"])
    joblib.dump(model, cfg["paths"]["classifier_file"])
    log.info("saved -> %s, %s", cfg["paths"]["vectorizer_file"], cfg["paths"]["classifier_file"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    args = p.parse_args()
    main(args.config)
