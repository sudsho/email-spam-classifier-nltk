# email-spam-classifier-nltk

Spam classifier for SMS / email messages. Pipeline: NLTK text preprocessing
+ TF-IDF features + Multinomial Naive Bayes (with Logistic Regression as a
baseline to compare). Served as a small Flask app.

## Problem

Given a raw text message, predict whether it is spam (1) or ham (0) and
return a calibrated-ish probability.

## Dataset

[SMS Spam Collection v.1](http://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)
from the UCI ML repository. 5,574 English SMS messages, ~13.4% spam. A small
sample is checked into `data/spam.csv`. Run `python scripts/download_data.py`
for the full file.

## Pipeline

1. NLTK preprocessing: lowercase, strip urls/numbers/punct, tokenize, remove
   English stopwords, lemmatize with WordNet.
2. TF-IDF vectorizer with unigrams + bigrams.
3. Multinomial NB (default) or Logistic Regression.
4. Serialize vectorizer + classifier with joblib.

## Setup

```
pip install -r requirements.txt
python nltk_setup.py
python scripts/download_data.py
python -m src.train --config configs/default.yaml
```

## TODO

- evaluate.py and confusion matrix
- flask app
- deploy to heroku
