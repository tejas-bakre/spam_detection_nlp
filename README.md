# SMS Spam Detection with Naive Bayes

A Natural Language Processing project that classifies SMS messages as **spam** or **ham** (not spam) using a Multinomial Naive Bayes classifier with Bag-of-Words / TF-IDF features.

## Results

| Metric | Score |
|--------|-------|
| Accuracy | ~98.5% |
| ROC-AUC | ~0.99 |
| CV Accuracy (5-fold) | ~98.2% ± 0.4% |

## Project Structure

```
spam_detection_nlp/
├── spam_classifier.py       # Main training & evaluation script
├── requirements.txt         # Python dependencies
├── data/
│   ├── SMSSpamCollection.tsv  # UCI SMS Spam Collection dataset
│   └── dataset_readme.txt     # Original dataset documentation
└── results/                 # Auto-generated plots (after running)
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── label_distribution.png
```

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# 2. Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
# Run with default Bag-of-Words vectorizer
python spam_classifier.py

# Run with TF-IDF vectorizer
python spam_classifier.py --vectorizer tfidf

# Skip saving result plots
python spam_classifier.py --no-plots
```

## How It Works

1. **Data Loading** — Loads the UCI SMS Spam Collection (5,572 messages: 87% ham, 13% spam)
2. **Preprocessing** — Removes non-alphabetic characters, lowercases, removes stopwords, applies Porter stemming
3. **Feature Engineering** — Converts text to numerical features using Bag-of-Words or TF-IDF (up to 5,000 features, unigrams + bigrams)
4. **Training** — Fits a Multinomial Naive Bayes model on 80% of the data
5. **Evaluation** — Reports accuracy, ROC-AUC, classification report, and saves plots to `results/`
6. **Demo** — Runs inference on 5 sample messages

## Dataset

**UCI SMS Spam Collection**  
- 5,572 SMS messages labeled as `ham` (4,825) or `spam` (747)  
- Source: [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/sms+spam+collection)  
- License: Public domain (research use)

## Tech Stack

- **Python 3.9+**
- `scikit-learn` — ML models, vectorization, evaluation
- `nltk` — stopwords, stemming
- `pandas` / `numpy` — data manipulation
- `matplotlib` / `seaborn` — visualization
