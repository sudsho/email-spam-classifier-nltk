"""NLTK based text preprocessing for sms / email messages."""
import re

# stopwords / lemmatizer are imported lazily so that nltk_setup hasn't to run
# before this module can be imported (helpful for tests).

_URL_RE = re.compile(r"http\S+|www\.\S+", re.IGNORECASE)
_NUM_RE = re.compile(r"\b\d+\b")
_PUNCT_RE = re.compile(r"[^a-z\s]")


def basic_clean(text):
    """lowercase, strip urls, strip numbers and punctuation."""
    if text is None:
        return ""
    s = str(text).lower()
    s = _URL_RE.sub(" ", s)
    s = _NUM_RE.sub(" ", s)
    s = _PUNCT_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s
