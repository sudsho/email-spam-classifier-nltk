"""NLTK based text preprocessing for sms / email messages."""
import re

# stopwords / lemmatizer are imported lazily so nltk_setup hasn't to have run
# before this module can be imported (helps with tests).

_URL_RE = re.compile(r"http\S+|www\.\S+", re.IGNORECASE)
_NUM_RE = re.compile(r"\b\d+\b")
_PUNCT_RE = re.compile(r"[^a-z\s]")

_STOP = None
_LEMMA = None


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
        return text.split()
    except Exception:
        return text.split()


def get_stopwords():
    global _STOP
    if _STOP is None:
        try:
            from nltk.corpus import stopwords
            _STOP = set(stopwords.words("english"))
        except Exception:
            # minimal fallback list
            _STOP = set("a an the is are was were be been being of in on at to for with by and or but if not no".split())
    return _STOP


def get_lemmatizer():
    global _LEMMA
    if _LEMMA is None:
        try:
            from nltk.stem import WordNetLemmatizer
            _LEMMA = WordNetLemmatizer()
        except Exception:
            _LEMMA = None
    return _LEMMA
