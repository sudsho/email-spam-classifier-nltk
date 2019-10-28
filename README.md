# email-spam-classifier-nltk

Spam classifier for SMS / email messages. NLTK preprocessing + TF-IDF +
Multinomial Naive Bayes (with Logistic Regression as a baseline). Served as a
small Flask app, deployable on Heroku.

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
│   ├── download_data.py    UCI fetch
│   └── compare_models.py   NB vs LR side by side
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
