# backend/train_tfidf.py
import os, joblib, numpy as np
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, f1_score

os.makedirs("backend/models", exist_ok=True)

print("🔹 Loading IMDb dataset…")
ds = load_dataset("imdb")  # train/test splits
X_train_full = ds["train"]["text"]
y_train_full = ds["train"]["label"]
X_test = ds["test"]["text"]
y_test = ds["test"]["label"]

# validation set ayır
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.15, random_state=42, stratify=y_train_full
)

print("🔹 Building pipeline (TF-IDF + LogisticRegression)…")
pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=3, stop_words="english", max_features=200_000)),
    ("clf", LogisticRegression(max_iter=2000, n_jobs=None, C=2.0))
])

print("🔹 Training…")
pipe.fit(X_train, y_train)

print("🔹 Validation metrics:")
y_pred_val = pipe.predict(X_val)
print(classification_report(y_val, y_pred_val, digits=4))
print("Macro F1 (val):", f1_score(y_val, y_pred_val, average="macro"))

print("🔹 Test metrics:")
y_pred_test = pipe.predict(X_test)
print(classification_report(y_test, y_pred_test, digits=4))
print("Macro F1 (test):", f1_score(y_test, y_pred_test, average="macro"))

out_path = "backend/models/tfidf_lr.pkl"
joblib.dump(pipe, out_path)
print(f"✅ Model saved to {out_path}")
