"""TF-IDF vectorizer wrapper."""
from sklearn.feature_extraction.text import TfidfVectorizer


def build_vectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, sublinear_tf=True):
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=tuple(ngram_range),
        min_df=min_df,
        sublinear_tf=sublinear_tf,
    )
