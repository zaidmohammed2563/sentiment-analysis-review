"""
preprocess.py
-------------
Text cleaning and tokenization pipeline for customer reviews.

Usage:
    python src/preprocess.py --input data/raw/reviews.csv --output data/processed/
"""

import argparse
import re
import string
import logging
from pathlib import Path

import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizerFast

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)

STOP_WORDS   = set(stopwords.words("english"))
LABEL_MAP    = {"positive": 2, "neutral": 1, "negative": 0}
REVERSE_MAP  = {v: k for k, v in LABEL_MAP.items()}
MAX_LENGTH   = 128


def clean_text(text: str) -> str:
    """Lowercase, remove HTML, punctuation, numbers, extra spaces."""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)           # strip HTML tags
    text = re.sub(r"http\S+|www\S+", " ", text)    # strip URLs
    text = re.sub(r"[^a-z\s]", " ", text)          # keep only letters
    text = re.sub(r"\s+", " ", text).strip()
    return text


def assign_label_from_rating(rating: float) -> str:
    """Convert numeric star rating to sentiment label."""
    if rating >= 4:
        return "positive"
    elif rating == 3:
        return "neutral"
    else:
        return "negative"


def load_and_clean(input_path: str) -> pd.DataFrame:
    log.info("Loading data from %s", input_path)
    df = pd.read_csv(input_path)

    required = {"review_text", "rating"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required}. Found: {set(df.columns)}")

    log.info("Raw shape: %s", df.shape)
    df = df.dropna(subset=["review_text"]).copy()
    df["cleaned_text"] = df["review_text"].apply(clean_text)
    df["label"]        = df["rating"].apply(assign_label_from_rating)
    df["label_id"]     = df["label"].map(LABEL_MAP)

    # Remove empty reviews after cleaning
    df = df[df["cleaned_text"].str.len() > 5]
    log.info("Cleaned shape: %s", df.shape)
    log.info("Label distribution:\n%s", df["label"].value_counts())
    return df


def tokenize_and_save(df: pd.DataFrame, output_dir: str):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    train_df, temp_df = train_test_split(df, test_size=0.3, stratify=df["label_id"], random_state=42)
    val_df,   test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df["label_id"], random_state=42)

    log.info("Split — train: %d | val: %d | test: %d", len(train_df), len(val_df), len(test_df))

    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        encodings = tokenizer(
            split_df["cleaned_text"].tolist(),
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )
        out_file = output_path / f"{split_name}.csv"
        split_df[["cleaned_text", "label", "label_id"]].reset_index(drop=True).to_csv(out_file, index=False)
        log.info("Saved %s → %s", split_name, out_file)

    log.info("Preprocessing complete.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  required=True,       help="Path to raw CSV")
    parser.add_argument("--output", default="data/processed/", help="Output directory")
    args = parser.parse_args()

    df = load_and_clean(args.input)
    tokenize_and_save(df, args.output)


if __name__ == "__main__":
    main()
