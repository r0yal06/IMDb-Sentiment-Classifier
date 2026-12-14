import re
import string
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Project paths
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "IMDB Dataset.csv"
MODEL_DIR = BASE_DIR / "models"


# Text cleaning
def clean_text(text):
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("'", "")

    text = text.translate(str.maketrans(
        string.punctuation.replace("'", ""),
        " " * (len(string.punctuation) - 1)
    ))

    text = re.sub(r"\s+", " ", text).strip()

    return text


# Load dataset
df = pd.read_csv(DATA_PATH)

df["cleaned_review"] = df["review"].apply(clean_text)

df["sentiment"] = df["sentiment"].map({
    "positive": 1,
    "negative": 0
})


# Split dataset
X = df["cleaned_review"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Convert text into numerical features
vectorizer = CountVectorizer(max_features=10000)

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)


# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vectorized, y_train)


# Evaluate model
predictions = model.predict(X_test_vectorized)

accuracy = accuracy_score(y_test, predictions)

print(f"Model accuracy: {accuracy:.4f}")


# Save model and vectorizer
MODEL_DIR.mkdir(exist_ok=True)

joblib.dump(
    {
        "model": model,
        "vectorizer": vectorizer
    },
    MODEL_DIR / "sentiment_model.joblib"
)

print("Model saved successfully!")