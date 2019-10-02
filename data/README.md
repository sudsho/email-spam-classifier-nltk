# data

we use the SMS Spam Collection from the UCI ML repo:

http://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection

original file is `SMSSpamCollection`, tab-separated, two columns: label (`ham`/`spam`) and message text.
re-saved as `spam.csv` (csv with header `label,text`) for convenience.

5,574 messages, ~13.4% spam.

run `python scripts/download_data.py` to fetch a fresh copy.
