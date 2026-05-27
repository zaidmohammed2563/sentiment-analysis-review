"""
predict.py
----------
Inference wrapper for the fine-tuned DistilBERT sentiment model.

Usage:
    # Single text
    python src/predict.py --text "Great product, loved it!"

    # Batch CSV
    python src/predict.py --input data/raw/new_reviews.csv --output results.csv
"""

import argparse
import logging
from pathlib import Path

import torch
import pandas as pd
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

LABEL_NAMES = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}
DEFAULT_MODEL_DIR = "models/fine_tuned/"


class SentimentPredictor:
    def __init__(self, model_dir: str = DEFAULT_MODEL_DIR):
        log.info("Loading model from %s", model_dir)
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
        self.model     = DistilBertForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        log.info("Model loaded on %s", self.device)

    def predict(self, text: str) -> dict:
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True,
            padding="max_length", max_length=128
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs   = torch.softmax(logits, dim=-1).squeeze().cpu().tolist()
        pred_id = int(torch.argmax(logits, dim=-1).item())

        return {
            "label":      LABEL_NAMES[pred_id],
            "confidence": round(probs[pred_id], 4),
            "scores": {
                "NEGATIVE": round(probs[0], 4),
                "NEUTRAL":  round(probs[1], 4),
                "POSITIVE": round(probs[2], 4),
            }
        }

    def predict_batch(self, texts: list[str], batch_size: int = 32) -> list[dict]:
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = self.tokenizer(
                batch, return_tensors="pt", truncation=True,
                padding="max_length", max_length=128
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = self.model(**inputs).logits
            probs   = torch.softmax(logits, dim=-1).cpu().tolist()
            pred_ids = torch.argmax(logits, dim=-1).cpu().tolist()
            for pid, prob in zip(pred_ids, probs):
                results.append({
                    "label":      LABEL_NAMES[pid],
                    "confidence": round(prob[pid], 4),
                })
            log.info("Processed batch %d/%d", min(i + batch_size, len(texts)), len(texts))
        return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--text",   help="Single review text to classify")
    parser.add_argument("--input",  help="CSV with 'review_text' column for batch inference")
    parser.add_argument("--output", default="results.csv", help="Output CSV path")
    args = parser.parse_args()

    predictor = SentimentPredictor(args.model_dir)

    if args.text:
        result = predictor.predict(args.text)
        print(f"\nText  : {args.text}")
        print(f"Label : {result['label']}  (confidence: {result['confidence']})")
        print(f"Scores: {result['scores']}\n")

    elif args.input:
        df = pd.read_csv(args.input)
        assert "review_text" in df.columns, "CSV must have 'review_text' column"
        log.info("Running batch inference on %d reviews...", len(df))
        preds = predictor.predict_batch(df["review_text"].fillna("").tolist())
        df["predicted_label"]      = [p["label"]      for p in preds]
        df["prediction_confidence"] = [p["confidence"] for p in preds]
        df.to_csv(args.output, index=False)
        log.info("Results saved to %s", args.output)
        print(df["predicted_label"].value_counts())

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
