"""NLTK based text preprocessing for sms / email messages."""
import re

# stopwords / lemmatizer are imported lazily so nltk_setup hasn't to have run
# before this module can be imported (helps with tests).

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


def tokenize(text):
    """tokenize using nltk word_tokenize. falls back to .split if unavailable."""
    try:
        from nltk.tokenize import word_tokenize
        return word_tokenize(text)
    except LookupError:
        # nltk corpora not downloaded
        return text.split()
    except Exception:
        return text.split()
