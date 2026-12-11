
import json
import time
import re
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models" / "bert"

THRESHOLDS_PATH = (
    ROOT_DIR / "results" / "Bert" / "best_thresholds (1).json"
)


# Original BERT settings
MAX_LENGTH = 128

LABELS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]


# Original project preprocessing function
def clean_text(text):

    if not isinstance(text, str):
        return ""

    # Remove HTML tags
    text = re.sub(r"</?[\w][^>]*>", " ", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Convert to lowercase
    text = text.lower()

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


class BertPredictor:

    def __init__(self):

        self.device = torch.device("cpu")

        # Check that trained model weights exist
        if not any(
            (MODEL_DIR / filename).is_file()
            for filename in [
                "model.safetensors",
                "pytorch_model.bin",
            ]
        ):
            raise FileNotFoundError(
                "Trained BERT model weights are missing."
            )

        # Load optimized thresholds
        with open(THRESHOLDS_PATH, "r", encoding="utf-8") as file:
            self.thresholds = json.load(file)

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_DIR),
            local_files_only=True
        )

        # Load trained model
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(MODEL_DIR),
            local_files_only=True
        )

        # Verify model label order
        model_labels = [
            self.model.config.id2label[i]
            for i in range(self.model.config.num_labels)
        ]

        if model_labels != LABELS:
            raise ValueError("Unexpected BERT label order.")

        self.model.to(self.device)
        self.model.eval()

    def predict(self, comment: str):

        if not isinstance(comment, str) or not comment.strip():
            raise ValueError("Comment cannot be empty.")

        start_time = time.perf_counter()

        # Apply original training preprocessing
        cleaned_comment = clean_text(comment)

        if not cleaned_comment:
            raise ValueError(
                "Comment is empty after text preprocessing."
            )

        # Tokenize the cleaned comment
        inputs = self.tokenizer(
            cleaned_comment,
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        # Generate predictions
        with torch.inference_mode():
            outputs = self.model(**inputs)
            probabilities = torch.sigmoid(outputs.logits)[0]

        probabilities = probabilities.cpu().tolist()

        results = []

        for label, probability in zip(LABELS, probabilities):

            threshold = self.thresholds[label]

            results.append({
                "label": label,
                "probability": float(probability),
                "threshold": float(threshold),
                "detected": probability >= threshold
            })

        detected_labels = [
            result["label"]
            for result in results
            if result["detected"]
        ]

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "model": "BERT",
            "is_toxic": bool(detected_labels),
            "detected_labels": detected_labels,
            "predictions": results,
            "inference_time_ms": round(elapsed_ms, 2)
        }


class AlbertPredictor(BertPredictor):

    def __init__(self):

        import csv

        self.device = torch.device("cpu")

        model_dir = ROOT_DIR / "models" / "albert"

        thresholds_path = (
            ROOT_DIR / "results" / "albert"
            / "metrics" / "albert_thresholds.csv"
        )

        if not (model_dir / "model.safetensors").is_file():
            raise FileNotFoundError(
                "Trained ALBERT model weights are missing."
            )

        with open(thresholds_path, encoding="utf-8") as file:
            self.thresholds = {
                row["label"]: float(row["threshold"])
                for row in csv.DictReader(file)
            }

        if set(self.thresholds) != set(LABELS):
            raise ValueError("Unexpected ALBERT thresholds.")

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            local_files_only=True
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir),
            local_files_only=True
        )

        model_labels = [
            self.model.config.id2label[i]
            for i in range(self.model.config.num_labels)
        ]

        expected = [f"LABEL_{i}" for i in range(6)]

        if model_labels != expected and model_labels != LABELS:
            raise ValueError("Unexpected ALBERT label configuration.")

        self.model.to(self.device)
        self.model.eval()

    def predict(self, comment: str):

        result = super().predict(comment)
        result["model"] = "ALBERT"

        return result
