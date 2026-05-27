"""
train.py
--------
Fine-tunes DistilBERT on the preprocessed customer reviews dataset.

Usage:
    python src/train.py --epochs 3 --batch-size 16 --lr 2e-5
"""

import argparse
import logging
import yaml
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from sklearn.metrics import accuracy_score, f1_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

LABEL_MAP   = {"negative": 0, "neutral": 1, "positive": 2}
NUM_LABELS  = 3
MODEL_NAME  = "distilbert-base-uncased"


class ReviewDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels    = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def load_split(path: str, tokenizer, max_len: int):
    df = pd.read_csv(path)
    texts  = df["cleaned_text"].tolist()
    labels = df["label_id"].tolist()
    encodings = tokenizer(texts, truncation=True, padding="max_length",
                          max_length=max_len, return_tensors=None)
    return ReviewDataset(encodings, labels)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir",   default="data/processed/")
    parser.add_argument("--output-dir", default="models/fine_tuned/")
    parser.add_argument("--epochs",     type=int,   default=3)
    parser.add_argument("--batch-size", type=int,   default=16)
    parser.add_argument("--lr",         type=float, default=2e-5)
    parser.add_argument("--max-len",    type=int,   default=128)
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    log.info("Loading tokenizer: %s", MODEL_NAME)
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)

    log.info("Loading datasets from %s", args.data_dir)
    train_ds = load_split(f"{args.data_dir}/train.csv", tokenizer, args.max_len)
    val_ds   = load_split(f"{args.data_dir}/val.csv",   tokenizer, args.max_len)

    log.info("Loading pre-trained model: %s  (num_labels=%d)", MODEL_NAME, NUM_LABELS)
    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        logging_steps=50,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    log.info("Starting training...")
    trainer.train()

    log.info("Saving model → %s", args.output_dir)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    log.info("Training complete.")


if __name__ == "__main__":
    main()
