"""Tiny Flask app to serve spam predictions."""
import os
import logging

from flask import Flask, request, jsonify, render_template

from src import predict


VECTORIZER_PATH = os.environ.get("SPAM_VECTORIZER", "models/tfidf.joblib")
CLASSIFIER_PATH = os.environ.get("SPAM_CLASSIFIER", "models/clf.joblib")

app = Flask(__name__)
log = logging.getLogger(__name__)

_LOADED = False


def _ensure_loaded():
    global _LOADED
    if _LOADED:
        return
    predict.load(VECTORIZER_PATH, CLASSIFIER_PATH)
    _LOADED = True


@app.route("/")
def index():
    return render_template("form.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict_route():
    _ensure_loaded()

    if request.is_json:
        payload = request.get_json(silent=True) or {}
        text = payload.get("text", "")
    else:
        text = request.form.get("text", "")

    if not text:
        return jsonify({"error": "missing 'text' field"}), 400

    try:
        label, proba = predict.predict_one(text)
    except Exception as exc:
        log.exception("predict failed")
        return jsonify({"error": str(exc)}), 500

    return jsonify({
        "label": label,
        "spam_probability": proba,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
