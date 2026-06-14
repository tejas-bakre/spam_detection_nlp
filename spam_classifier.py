import re
import os
import logging
import argparse
import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Constants
DATA_PATH = os.path.join("data", "SMSSpamCollection.tsv")
RESULTS_DIR = "results"
MAX_FEATURES = 5000
TEST_SIZE = 0.20
RANDOM_STATE = 42


# Setup 
def download_nltk_resources():
    """Download required NLTK data if not already present."""
    resources = ["stopwords", "punkt"]
    for resource in resources:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            logger.info(f"Downloading NLTK resource: {resource}")
            nltk.download(resource, quiet=True)


# Data Loading 
def load_data(path: str) -> pd.DataFrame:
    """Load and validate the SMS spam dataset."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. "
            "Please place SMSSpamCollection.tsv in the data/ directory."
        )
    df = pd.read_csv(path, sep="\t", names=["label", "message"])
    logger.info(f"Loaded {len(df)} messages from '{path}'")
    logger.info(f"Label distribution:\n{df['label'].value_counts().to_string()}")
    return df


# Preprocessing 
def preprocess_text(messages: pd.Series) -> list[str]:
    """
    Clean and stem messages:
    1. Remove non-alphabetic characters
    2. Lowercase
    3. Remove stopwords
    4. Apply Porter stemming
    """
    ps = PorterStemmer()
    stop_words = set(stopwords.words("english"))
    corpus = []

    for message in messages:
        # Keep only letters
        text = re.sub(r"[^a-zA-Z]", " ", str(message))
        text = text.lower().split()
        # Stem and remove stopwords
        text = [ps.stem(word) for word in text if word not in stop_words]
        corpus.append(" ".join(text))

    logger.info(f"Preprocessed {len(corpus)} messages")
    return corpus


# Feature Engineering 
def build_features(corpus: list[str], vectorizer_type: str = "count"):
    """Vectorize text using Bag-of-Words or TF-IDF."""
    if vectorizer_type == "tfidf":
        vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=(1, 2))
        logger.info("Using TF-IDF vectorizer")
    else:
        vectorizer = CountVectorizer(max_features=MAX_FEATURES, ngram_range=(1, 2))
        logger.info("Using Count (Bag-of-Words) vectorizer")

    X = vectorizer.fit_transform(corpus).toarray()
    logger.info(f"Feature matrix shape: {X.shape}")
    return X, vectorizer


# Training & Evaluation 
def train_and_evaluate(X, y, save_plots: bool = True):
    """Train Multinomial Naive Bayes and evaluate performance."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # Encode labels
    y_train_enc = (y_train == "spam").astype(int)
    y_test_enc = (y_test == "spam").astype(int)

    model = MultinomialNB()
    model.fit(X_train, y_train_enc)

    # Cross-validation
    cv_scores = cross_val_score(model, X_train, y_train_enc, cv=5, scoring="accuracy")
    logger.info(f"5-Fold CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test_enc, y_pred)
    roc_auc = roc_auc_score(y_test_enc, y_proba)
    cm = confusion_matrix(y_test_enc, y_pred)

    print("\n" + "=" * 55)
    print("           MODEL EVALUATION RESULTS")
    print("=" * 55)
    print(f"  Accuracy : {accuracy:.4f}  ({accuracy*100:.2f}%)")
    print(f"  ROC-AUC  : {roc_auc:.4f}")
    print("\n" + classification_report(y_test_enc, y_pred, target_names=["Ham", "Spam"]))
    print("=" * 55)

    if save_plots:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        _plot_confusion_matrix(cm, save=True)
        _plot_roc_curve(y_test_enc, y_proba, roc_auc, save=True)
        _plot_label_distribution(y_test, save=True)
        logger.info(f"Plots saved to '{RESULTS_DIR}/'")

    return model, accuracy, roc_auc


def _plot_confusion_matrix(cm: np.ndarray, save: bool = False):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Ham", "Spam"],
        yticklabels=["Ham", "Spam"],
        ax=ax,
    )
    ax.set_title("Confusion Matrix — SMS Spam Classifier", fontsize=14, fontweight="bold")
    ax.set_ylabel("Actual Label")
    ax.set_xlabel("Predicted Label")
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.show()


def _plot_roc_curve(y_true, y_proba, roc_auc: float, save: bool = False):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color="steelblue", lw=2, label=f"ROC Curve (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — SMS Spam Classifier", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(RESULTS_DIR, "roc_curve.png"), dpi=150)
    plt.show()


def _plot_label_distribution(y: pd.Series, save: bool = False):
    counts = y.value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ["#4CAF50", "#F44336"]
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="black", width=0.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 10,
                str(val), ha="center", va="bottom", fontweight="bold")
    ax.set_title("Dataset Label Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Label")
    ax.set_ylabel("Count")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Ham (Not Spam)", "Spam"])
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save:
        fig.savefig(os.path.join(RESULTS_DIR, "label_distribution.png"), dpi=150)
    plt.show()


# Prediction Interface 
def predict_message(model, vectorizer, message: str) -> dict:
    """Predict whether a single message is spam or ham."""
    ps = PorterStemmer()
    stop_words = set(stopwords.words("english"))

    text = re.sub(r"[^a-zA-Z]", " ", message).lower().split()
    text = [ps.stem(w) for w in text if w not in stop_words]
    processed = " ".join(text)

    features = vectorizer.transform([processed]).toarray()
    prediction = model.predict(features)[0]
    confidence = model.predict_proba(features)[0].max()

    return {
        "message": message,
        "prediction": "SPAM" if prediction == 1 else "HAM",
        "confidence": round(confidence * 100, 2),
    }


# CLI 
def run_demo(model, vectorizer):
    """Run prediction on a few example messages."""
    samples = [
        "Congratulations! You've won a FREE iPhone. Click here to claim your prize now!",
        "Hey, are we still meeting for lunch tomorrow?",
        "URGENT: Your account has been compromised. Call 0800-FREE now to secure it.",
        "Can you pick up some groceries on your way home?",
        "Win £1000 cash! Text WIN to 87121 now. T&Cs apply.",
    ]
    print("\n" + "=" * 55)
    print("              PREDICTION DEMO")
    print("=" * 55)
    for msg in samples:
        result = predict_message(model, vectorizer, msg)
        label = f"[{result['prediction']}]"
        print(f"\n{label:8s} ({result['confidence']}% confidence)")
        print(f"         \"{result['message'][:60]}{'...' if len(result['message'])>60 else ''}\"")
    print("=" * 55)



def main():
    parser = argparse.ArgumentParser(description="SMS Spam Classifier")
    parser.add_argument(
        "--vectorizer", choices=["count", "tfidf"], default="count",
        help="Text vectorization method (default: count)"
    )
    parser.add_argument(
        "--no-plots", action="store_true",
        help="Skip saving result plots"
    )
    args = parser.parse_args()

    logger.info("Starting SMS Spam Classifier")

    download_nltk_resources()
    df = load_data(DATA_PATH)
    corpus = preprocess_text(df["message"])
    X, vectorizer = build_features(corpus, vectorizer_type=args.vectorizer)
    model, accuracy, roc_auc = train_and_evaluate(
        X, df["label"], save_plots=not args.no_plots
    )
    run_demo(model, vectorizer)

    logger.info(f"Final Accuracy: {accuracy:.4f} | ROC-AUC: {roc_auc:.4f}")
    logger.info("Done.")


if __name__ == "__main__":
    main()
