# Model Card — DistilBERT Sentiment Classifier

## Model Details
- **Base model:** `distilbert-base-uncased`
- **Task:** 3-class sentiment classification (Positive / Neutral / Negative)
- **Fine-tuned on:** Amazon product reviews (subset, ~14,000 samples)
- **Framework:** HuggingFace Transformers 4.38

## Training Details
| Hyperparameter | Value |
|----------------|-------|
| Epochs | 3 |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Warmup ratio | 0.1 |
| Max sequence length | 128 |
| Optimizer | AdamW |
| Early stopping patience | 2 |

## Evaluation Results (held-out test set, n=2,000)

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Negative | 0.934 | 0.921 | 0.927 |
| Neutral | 0.871 | 0.883 | 0.877 |
| Positive | 0.941 | 0.938 | 0.939 |
| **Macro avg** | **0.915** | **0.914** | **0.914** |

**Overall accuracy: 91.3%**

## Limitations
- Trained on English reviews only
- Performance degrades on very short reviews (< 5 words)
- Neutral class has the most ambiguity — edge cases can be misclassified as Positive

## Intended Use
Educational / portfolio project. Not intended for production deployment without further validation.
