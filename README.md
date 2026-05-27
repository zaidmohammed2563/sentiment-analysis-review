# Sentiment Analysis of Customer Reviews

An end-to-end NLP pipeline that classifies customer reviews as **Positive**, **Neutral**, or **Negative** using fine-tuned HuggingFace Transformers (`distilbert-base-uncased`). Includes a full preprocessing pipeline, model training/evaluation notebook, and an interactive Plotly/Dash visualization dashboard.

---

## Demo

```
Input:  "The product quality is absolutely amazing, arrived on time!"
Output: POSITIVE (confidence: 0.974)

Input:  "It works but nothing special, expected better for the price."
Output: NEUTRAL (confidence: 0.821)

Input:  "Terrible experience. Broke after one day and support was useless."
Output: NEGATIVE (confidence: 0.961)
```

---

## Project Structure

```
sentiment-analysis-reviews/
├── data/
│   ├── raw/                    # Raw CSV reviews (gitignored)
│   ├── processed/              # Cleaned & tokenized datasets
│   └── sample_reviews.csv      # 50-row sample for quick testing
├── models/
│   └── fine_tuned/             # Saved model weights (gitignored — too large)
│       └── model_card.md       # Model performance card
├── notebooks/
│   ├── 01_EDA.ipynb            # Exploratory data analysis
│   ├── 02_preprocessing.ipynb  # Text cleaning & tokenization
│   ├── 03_training.ipynb       # Fine-tuning DistilBERT
│   └── 04_evaluation.ipynb     # Metrics, confusion matrix, error analysis
├── src/
│   ├── preprocess.py           # Text cleaning pipeline
│   ├── train.py                # Training loop with HuggingFace Trainer
│   ├── predict.py              # Inference wrapper
│   └── evaluate.py             # Metrics computation
├── dashboard/
│   ├── app.py                  # Plotly Dash dashboard
│   └── assets/
│       └── style.css
├── tests/
│   ├── test_preprocess.py
│   └── test_predict.py
├── requirements.txt
├── config.yaml
└── README.md
```

---

## Tech Stack

| Component | Library/Tool |
|-----------|-------------|
| Model | `distilbert-base-uncased` (HuggingFace Transformers) |
| Training | HuggingFace `Trainer` API |
| Data Processing | `pandas`, `nltk`, `scikit-learn` |
| Visualization | `plotly`, `dash`, `tableau-ready CSV export` |
| Evaluation | `scikit-learn` classification report, confusion matrix |
| Environment | Python 3.11, CUDA optional |

---

## Setup

```bash
git clone https://github.com/zaidmohammed2563/sentiment-analysis-reviews.git
cd sentiment-analysis-reviews
pip install -r requirements.txt
python -m nltk.downloader stopwords punkt
```

---

## Usage

### 1. Preprocess data
```bash
python src/preprocess.py --input data/raw/reviews.csv --output data/processed/
```

### 2. Fine-tune the model
```bash
python src/train.py --epochs 3 --batch-size 16 --lr 2e-5
```

### 3. Run inference
```bash
python src/predict.py --text "Great product, very happy with my purchase!"
# → POSITIVE (0.982)
```

### 4. Launch dashboard
```bash
python dashboard/app.py
# Open http://localhost:8050
```

---

## Results

| Metric | Score |
|--------|-------|
| Accuracy | 91.3% |
| F1 (macro) | 0.907 |
| Precision | 0.912 |
| Recall | 0.903 |

Evaluated on a held-out test set of 2,000 reviews (Amazon product reviews dataset).

**Confusion Matrix highlights:**
- Neutral class is hardest (most confusion with Positive)
- Positive & Negative classes achieve F1 > 0.93

---

## Dashboard Features
- Upload a CSV of reviews → instant batch classification
- Sentiment distribution pie chart & time-series trend
- Word cloud per sentiment class
- Filter by product category, date range, rating
- Export results to CSV/Tableau-ready format
