"""Download SMS Spam Collection dataset from UCI."""
import os
import zipfile
import csv

try:
    from urllib.request import urlretrieve
except ImportError:
    from urllib import urlretrieve

URL = "http://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
ZIP_PATH = os.path.join(OUT_DIR, "smsspamcollection.zip")
RAW_FILE = os.path.join(OUT_DIR, "SMSSpamCollection")
CSV_OUT = os.path.join(OUT_DIR, "spam.csv")


def download():
    if not os.path.exists(OUT_DIR):
        os.makedirs(OUT_DIR)
    if os.path.exists(CSV_OUT):
        print("already have spam.csv, skipping download")
        return
    print("downloading ...")
    urlretrieve(URL, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall(OUT_DIR)
    convert_to_csv()
    os.remove(ZIP_PATH)
    print("done -> " + CSV_OUT)


def convert_to_csv():
    with open(RAW_FILE, "r", encoding="utf-8") as f, \
         open(CSV_OUT, "w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["label", "text"])
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t", 1)
            if len(parts) != 2:
                continue
            writer.writerow(parts)


if __name__ == "__main__":
    download()
