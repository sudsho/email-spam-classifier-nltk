# heroku deploy

short cheatsheet for deploying this app to heroku.

```
heroku create email-spam-classifier
heroku buildpacks:set heroku/python
git push heroku master
```

the release phase from `Procfile` runs `python nltk_setup.py` to download
nltk corpora into the dyno.

before pushing make sure `models/tfidf.joblib` and `models/clf.joblib` are
checked in (they're small) - or train inside the dyno via:

```
heroku run python -m src.train
```

quick health check:

```
curl https://<app>.herokuapp.com/health
```

env vars (optional):

- `SPAM_VECTORIZER` - path to vectorizer joblib file (default models/tfidf.joblib)
- `SPAM_CLASSIFIER` - path to classifier joblib file (default models/clf.joblib)
- `PORT` - flask listens on this port
