# IMDb Sentiment Analysis

## Project

This project uses machine learning to classify IMDb movie reviews as positive or negative. The dataset contains 50,000 reviews, with 25,000 reviews in each sentiment class.

The work follows a basic text-classification pipeline: inspect the data, clean the reviews, convert text into numerical features, train a classifier, and evaluate its predictions on reviews that were not used during training.

## Dataset

- Dataset: IMDb Dataset of 50K Movie Reviews
- Input column: `review`
- Target column: `sentiment`
- Classes: `positive` and `negative`
- Total reviews: 50,000
- Class distribution: 25,000 positive and 25,000 negative

Download the CSV dataset and place it in the `data` folder. The notebook expects the file to be named `IMDB Dataset.csv`.

## Method

The reviews are prepared with a small cleaning function. It converts text to lowercase, removes `<br />` HTML tags, removes punctuation, and normalizes extra spaces.

The sentiment labels are converted to numbers:

- `positive` → `1`
- `negative` → `0`

The data is split into training and test sets using an 80/20 split. `random_state=42` is used so the split can be reproduced, and `stratify=y` keeps the class balance consistent in both sets.

`CountVectorizer` converts the cleaned reviews into word-count features. It is limited to 10,000 features. The vectorizer is fitted on the training reviews only, then used to transform the test reviews. This keeps information from the test set out of the vocabulary-building step.

A Logistic Regression classifier is trained on these features.

## Model Results

Two feature settings were tested:

| Feature setting | Accuracy |
|---|---:|
| Unigram (`ngram_range=(1, 1)`) | 88.13% |
| Unigram + Bigram (`ngram_range=(1, 2)`) | 87.59% |

The Unigram model achieved the higher overall accuracy in these experiments. The Unigram + Bigram model classified the test phrase `not bad at all` as positive, while the Unigram model classified it as negative.

The current notebook uses the Unigram + Bigram setting. Its classification report is:

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.87 | 0.88 | 0.88 | 5,000 |
| Positive | 0.88 | 0.87 | 0.88 | 5,000 |

Accuracy on the 10,000-review test set: **87.59%**.

These results describe performance on this particular split. A few manually written examples are useful for checking behavior, but they are not a substitute for evaluation on a labeled test set.

## Prediction

The notebook includes a `predict_sentiment(text)` function. It cleans a new review, transforms it with the fitted vectorizer, and returns either `positive` or `negative`.

Several short and more complex sentences are tested in the notebook. The examples show that the model can handle many straightforward reviews, but it can struggle with contrast, negation, mixed opinions, and context. This is expected for a Bag-of-Words approach: it uses word and word-pair counts rather than interpreting the full meaning of a sentence.

## Project Structure

```text
IMDB-Sentiment-Classifier/
├── data/
│   └── IMDB Dataset.csv
├── notebook/
│   └── sentiment-analysis-final.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

The dataset file is not required to be committed to the repository. If it is kept out of GitHub, download it separately and place it in `data/` before running the notebook.

## Setup

Create and activate a virtual environment, then install the required packages:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Open Jupyter Notebook and run `notebook/sentiment-analysis-final.ipynb` from top to bottom. The relative dataset path in the notebook is `../data/IMDB Dataset.csv`, so keep the folder structure shown above.

## Libraries

- pandas
- matplotlib
- scikit-learn
- jupyter
