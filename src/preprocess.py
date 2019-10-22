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
        except LookupError:
            _STOP = _fallback_stopwords()
        except Exception:
            _STOP = _fallback_stopwords()
        # extend with sms / texting noise tokens
        try:
            from src.stopwords_extra import EXTRA_STOPWORDS
            _STOP = _STOP.union(EXTRA_STOPWORDS)
        except Exception:
            pass
    return _STOP


def _fallback_stopwords():
    return set(
        "a an the is are was were be been being of in on at to for with by and or "
        "but if not no this that these those i you he she it we they me him her us "
        "them my your his hers our their".split()
    )


def get_lemmatizer():
    global _LEMMA
    if _LEMMA is None:
        try:
            from nltk.stem import WordNetLemmatizer
            _LEMMA = WordNetLemmatizer()
        except Exception:
            _LEMMA = None
    return _LEMMA


def preprocess(text, remove_stopwords=True, lemmatize=True, min_token_len=2):
    """full pipeline: basic_clean -> tokenize -> filter stopwords -> lemmatize.

    returns a single space-joined string ready for a sklearn vectorizer.
    """
    cleaned = basic_clean(text)
    if not cleaned:
        return ""
    toks = tokenize(cleaned)

    # filter early so stopword/lemma calls aren't done on noise
    toks = [t for t in toks if t.isalpha() and len(t) >= min_token_len]

    if remove_stopwords:
        stop = get_stopwords()
        toks = [t for t in toks if t not in stop]

    if lemmatize:
        lemma = get_lemmatizer()
        if lemma is not None:
            toks = [lemma.lemmatize(t) for t in toks]

    return " ".join(toks)


def preprocess_batch(texts, **kwargs):
    return [preprocess(t, **kwargs) for t in texts]
