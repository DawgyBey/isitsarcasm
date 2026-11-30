# Trains the sarcasm model and saves it for the web app.
# Put your datasets in the "data" folder (see the folder layout below).
# Any dataset that is missing is simply skipped, so you can add them one by one.
#
# data/
#   train-balanced-sarcasm.csv        (Reddit, Kaggle)
#   Sarcasm_Headlines_Dataset.json    (Headlines, Kaggle)
#   train.En.csv                      (iSarcasmEval)
#   GEN-sarc-notsarc.csv, HYP-sarc-notsarc.csv, RQ-sarc-notsarc.csv   (Sarcasm Corpus V2)

import glob
import os

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from text_utils import clean_text

MAX_PER_SOURCE = 15000   # so the big Reddit file doesn't drown out the small ones
parts = []               # each item is a small table with columns: clean_text, label


def add_source(name, texts, labels):
    """Clean the text, remove empty rows, and add the dataset to our list."""
    df = pd.DataFrame({"text": texts, "label": labels}).dropna()
    df["label"] = df["label"].astype(int)
    df["clean_text"] = df["text"].apply(clean_text)
    df = df[df["clean_text"] != ""]
    df = df[["clean_text", "label"]]
    if len(df) > MAX_PER_SOURCE:
        df = df.sample(MAX_PER_SOURCE, random_state=42)
    print(f"Loaded {name}: {len(df)} rows ({df['label'].mean() * 100:.0f}% sarcastic)")
    parts.append(df)


# 1. Reddit comments
if os.path.exists("data/train-balanced-sarcasm.csv"):
    d = pd.read_csv("data/train-balanced-sarcasm.csv")
    add_source("Reddit", d["comment"], d["label"])
else:
    print("Skipping Reddit (file not found)")

# 2. News headlines
if os.path.exists("data/Sarcasm_Headlines_Dataset.json"):
    d = pd.read_json("data/Sarcasm_Headlines_Dataset.json", lines=True)
    add_source("Headlines", d["headline"], d["is_sarcastic"])
else:
    print("Skipping Headlines (file not found)")

# 3. iSarcasmEval tweets (labels written by the tweet authors)
if os.path.exists("data/train.En.csv"):
    d = pd.read_csv("data/train.En.csv")
    text_col = "tweet" if "tweet" in d.columns else "text"
    add_source("iSarcasmEval", d[text_col], d["sarcastic"])
else:
    print("Skipping iSarcasmEval (file not found)")

# 4. Sarcasm Corpus V2 (GEN, HYP and RQ files, all in data/sarcasm2/)
v2_files = glob.glob("data/*-sarc-notsarc.csv")
if v2_files:
    v2 = pd.concat([pd.read_csv(f) for f in v2_files], ignore_index=True)
    label_col = "class" if "class" in v2.columns else "label"
    labels = v2[label_col].astype(str).str.strip().map({"sarc": 1, "notsarc": 0})
    add_source("Sarcasm Corpus V2", v2["text"], labels)
else:
    print("Skipping Sarcasm Corpus V2 (no *-sarc-notsarc.csv files in data)")

# 5. Tweets from Hugging Face (needs internet, skipped if it fails)
try:
    d = pd.read_csv("hf://datasets/nikesh66/Sarcasm-dataset/sarcasm_tweets.csv")
    add_source("HF tweets", d["Tweet"], d["Sarcasm (yes/no)"].map({"yes": 1, "no": 0}))
except Exception as e:
    print("Skipping HF tweets:", e)

if not parts:
    raise SystemExit("No datasets found. Check the data folder.")

data = pd.concat(parts, ignore_index=True).drop_duplicates(subset="clean_text")
print("\nTotal rows:", len(data))

X_train, X_test, y_train, y_test = train_test_split(
    data["clean_text"], data["label"], test_size=0.2, random_state=42, stratify=data["label"]
)

# Combine word patterns with character sequences to catch punctuation-heavy,
# misspelled, and informal sarcasm that word-only features miss.
vectorizer = FeatureUnion([
    ("word", TfidfVectorizer(
        max_features=50000, ngram_range=(1, 2), min_df=2, sublinear_tf=True
    )),
    ("char", TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), max_features=30000,
        min_df=2, sublinear_tf=True
    )),
])
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# class_weight="balanced" stops the model from favouring the bigger class
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train_vec, y_train)

preds = model.predict(X_test_vec)
print(f"Accuracy: {accuracy_score(y_test, preds) * 100:.2f}%")
print(classification_report(y_test, preds))

joblib.dump(model, "sarcasm_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
print("Saved sarcasm_model.pkl and tfidf_vectorizer.pkl")