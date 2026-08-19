# email-spam-classifier-nltk

Spam classifier for SMS / email messages. NLTK preprocessing + TF-IDF +
Multinomial Naive Bayes (with Logistic Regression as a baseline). Served as a
small Flask app, deployable on Heroku.

## Quick start (runs offline)

No network, no API keys, no downloads. The smoke trains on the bundled
`data/spam.csv` sample, prints held-out metrics, and exercises both the direct
predict call and the Flask HTTP endpoint. If the NLTK corpora are not installed
the preprocessing falls back to a bundled stopword list and a whitespace
tokenizer, so it still runs. Every `nltk.download` is neutralised inside the
smoke so it can never touch the network.

```
python -m scripts.smoke      # or: make smoke
```

Real output:

```
============================================================
spam classifier :: offline smoke
============================================================
[smoke] loaded 262 rows, spam pct 0.122

[smoke] held-out metrics
accuracy:    0.9623
precision:   1.0000
recall:      0.6667
f1:          0.8000
confusion matrix [ham,spam]:
   [[47, 0], [2, 4]]
              precision    recall  f1-score   support

         ham       0.96      1.00      0.98        47
        spam       1.00      0.67      0.80         6

    accuracy                           0.96        53
   macro avg       0.98      0.83      0.89        53
weighted avg       0.96      0.96      0.96        53

[smoke] direct predict path
  spam  p_spam=0.951  WINNER!! You have won a 900 prize reward! To cla
  spam  p_spam=0.846  Free entry in 2 a wkly comp to win FA Cup tkts,
   ham  p_spam=0.009  hey what time should we meet for lunch tomorrow
   ham  p_spam=0.002  ok i am on the way home now see you soon

[smoke] HTTP predict path (Flask test client)
  GET /health -> {'status': 'ok'}
  POST /predict (spam) -> {'label': 'spam', 'spam_probability': 0.9507528638285334}
  POST /predict (ham)  -> {'label': 'ham', 'spam_probability': 0.008925306371016307}

SMOKE OK (accuracy=0.9623, precision=1.0000, recall=0.6667)
```

Tests:

```
python -m pytest -q      # 10 passed
```

The `data/spam.csv` sample bundled in the repo is a 262-row slice of the SMS
Spam Collection. The full-dataset numbers in the Results section below come
from the complete 5,574-message corpus (fetch it with
`python scripts/download_data.py`, needs network).

## Problem

Given a raw text message, predict whether it is spam (1) or ham (0) and
return a calibrated-ish probability.

## Dataset

[SMS Spam Collection v.1](http://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)
from the UCI ML repository. 5,574 English SMS messages, ~13.4% spam. A small
sample is checked into `data/spam.csv`. Run `python scripts/download_data.py`
for the full file.

## Pipeline

1. NLTK preprocessing: lowercase, strip urls/numbers/punct, tokenize, drop
   short / non-alpha tokens, remove English stopwords (+ sms texting
   stopwords), lemmatize with WordNet.
2. TF-IDF vectorizer with unigrams + bigrams.
3. Multinomial NB (default) or Logistic Regression.
4. Serialize vectorizer + classifier with joblib.

## Layout

```
.
├── app.py                  Flask app (POST /predict, GET /, /health)
├── templates/form.html     simple browser form
├── configs/                yaml configs (default = NB, logreg.yaml = LR)
├── data/                   spam.csv (sample) + download script readme
├── notebooks/eda.ipynb     class balance, lengths, top n-grams
├── results/metrics.md      run numbers
├── scripts/
│   ├── smoke.py            offline end to end smoke (train + predict + http)
│   ├── download_data.py    UCI fetch
│   └── compare_models.py   NB vs LR side by side
├── Makefile                make smoke / make test / make train
├── src/
│   ├── data.py             csv loader
│   ├── preprocess.py       NLTK preprocessing pipeline
│   ├── vectorize.py        TF-IDF wrapper
│   ├── model.py            NB / LR factory
│   ├── train.py            CLI: python -m src.train --config ...
│   ├── predict.py          inference helpers
│   └── evaluate.py         metrics + confusion matrix
├── tests/                  pytest unit + smoke tests
├── nltk_setup.py           one-shot corpus download
├── Procfile, runtime.txt   Heroku
├── .travis.yml             CI
└── requirements.txt
```

## Setup

```
pip install -r requirements.txt
python nltk_setup.py
python scripts/download_data.py
python -m src.train --config configs/default.yaml
```

## Serve

```
python app.py
# or in prod
gunicorn app:app
```

POST a payload to `/predict`:

```
curl -X POST http://localhost:5000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text": "Free entry to win a prize, call now!"}'
```

Returns:

```
{"label": "spam", "spam_probability": 0.97}
```

## Results

On 80/20 split of the full dataset (seed 42):

| model               | accuracy | precision | recall | f1    |
|---------------------|----------|-----------|--------|-------|
| MultinomialNB       | 0.978    | 0.989     | 0.846  | 0.912 |
| LogisticRegression  | 0.976    | 1.000     | 0.819  | 0.901 |

See `results/metrics.md` for confusion matrix.

## Deploy (Heroku)

```
heroku create
heroku config:set PYTHONUNBUFFERED=1
git push heroku master
heroku run python -m src.train
```

The release phase in `Procfile` calls `nltk_setup.py` so the dyno has the
right corpora.

## Tests

```
pytest -q
```

## License

MIT.
