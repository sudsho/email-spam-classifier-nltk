"""Download NLTK corpora needed for preprocessing.

Run once after install, e.g. on Heroku release phase.
"""
import nltk

NEEDED = [
    "punkt",
    "stopwords",
    "wordnet",
]


def main():
    for name in NEEDED:
        print("downloading nltk:", name)
        nltk.download(name, quiet=True)


if __name__ == "__main__":
    main()
