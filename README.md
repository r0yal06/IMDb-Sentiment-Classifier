# IMDb Sentiment Classifier

A machine learning project that classifies IMDb movie reviews as **Positive** or **Negative** using Natural Language Processing (NLP) and Logistic Regression.

## Project Overview

This project uses the IMDb dataset containing 50,000 movie reviews to build a sentiment classification model.

The goal is to process movie reviews, extract text features, train a machine learning model, and predict the sentiment of new reviews.

## Dataset

- **Dataset:** IMDb Dataset of 50K Movie Reviews
- **Total reviews:** 50,000
- **Positive reviews:** 25,000
- **Negative reviews:** 25,000

Download the dataset from Kaggle:

[IMDb Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

After downloading, place `IMDB Dataset.csv` inside the `data/` directory.

## Project Structure

```text
IMDb-Sentiment-Classifier/
│
├── data/
│   └── .gitkeep
│
├── models/
│   └── sentiment_model.joblib
│
├── notebook/
│   └── sentiment-analysis-final.ipynb
│
├── train.py
├── predict.py
├── requirements.txt
└── README.md
```

## Methodology

The project follows these steps:

1. **Data Exploration:** Examining sample reviews, sentiment distribution, and review lengths.
2. **Text Preprocessing:** Converting text to lowercase, removing HTML tags and punctuation, and normalizing whitespace.
3. **Label Encoding:** Mapping positive sentiment to `1` and negative sentiment to `0`.
4. **Train-Test Split:** Splitting the dataset into 80% training data and 20% testing data.
5. **Feature Extraction:** Using `CountVectorizer(max_features=10000)` to convert text into numerical features.
6. **Model Training:** Training a Logistic Regression classifier with `max_iter=1000`.
7. **Evaluation:** Measuring model performance using accuracy and classification metrics.

### Unigram Approach

The project uses a **Unigram-based Bag of Words approach**.

Each word is treated as an individual feature. This allows the model to learn the relationship between individual words and sentiment.

The vectorizer is fitted only on the training data to prevent data leakage.

## Model Performance

The Unigram model achieved:

| Metric | Result |
|---|---:|
| Accuracy | **88.13%** |
| Training samples | 40,000 |
| Testing samples | 10,000 |
| Maximum features | 10,000 |

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Joblib
- Jupyter Notebook

## Installation

Clone the repository:

```bash
git clone https://github.com/r0yal06/IMDb-Sentiment-Classifier.git
```

Navigate to the project directory:

```bash
cd IMDb-Sentiment-Classifier
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Download the IMDb dataset from Kaggle and place `IMDB Dataset.csv` inside the `data/` directory.

## Training the Model

Run:

```bash
python train.py
```

This script preprocesses the dataset, trains the Logistic Regression model, evaluates its accuracy, and saves the trained model and vectorizer to:

```text
models/sentiment_model.joblib
```

## Making Predictions

Run:

```bash
python predict.py
```

Enter a movie review when prompted.

Example:

```text
IMDb Sentiment Classifier
Type 'exit' to quit.

Enter a movie review: This movie was absolutely fantastic!

Sentiment: POSITIVE
Confidence: 98.XX%
```

Type `exit` to close the program.

## Project Features

- Classification of movie reviews into positive and negative sentiment.
- Text preprocessing and feature extraction.
- Unigram-based text representation.
- Logistic Regression classification.
- Model evaluation on unseen test data.
- Saved model for reuse without retraining.
- Interactive terminal-based sentiment prediction.

## Author

**Royal Cəfərli**

GitHub: [r0yal06](https://github.com/r0yal06)
