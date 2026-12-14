import re
import string
import joblib

from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.joblib"


# Load trained model
saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
vectorizer = saved_data["vectorizer"]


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


# Predict sentiment
def predict_sentiment(text):
    cleaned_text = clean_text(text)

    vectorized_text = vectorizer.transform([cleaned_text])

    prediction = model.predict(vectorized_text)[0]

    probability = model.predict_proba(vectorized_text)[0]

    if prediction == 1:
        sentiment = "POSITIVE"
        confidence = probability[1]
    else:
        sentiment = "NEGATIVE"
        confidence = probability[0]

    return sentiment, confidence


# Terminal interface
print("IMDb Sentiment Classifier")
print("Type 'exit' to quit.")

while True:
    review = input("\nEnter a movie review: ")

    if review.lower() == "exit":
        print("Program closed.")
        break

    if not review.strip():
        print("Please enter a review.")
        continue

    sentiment, confidence = predict_sentiment(review)

    print(f"Sentiment: {sentiment}")
    print(f"Confidence: {confidence:.2%}")