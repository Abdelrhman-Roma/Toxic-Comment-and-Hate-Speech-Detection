import json
import time
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from torch import nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import precision_score, recall_score
from transformers import AutoConfig, AutoTokenizer
from transformers import AutoModelForSequenceClassification

torch.backends.quantized.engine = "onednn"
torch.set_num_threads(4)

LABELS = [
    "toxic", "severe_toxic", "obscene",
    "threat", "insult", "identity_hate"
]

SAMPLE_SIZE = 2000
BATCH_SIZE = 16

test = pd.read_csv("../processed/processed/test_processed.csv")
labels = pd.read_csv("../processed/raw/test_labels.csv")

assert test["id"].equals(labels["id"])

valid = (labels[LABELS] != -1).all(axis=1)

test = test.loc[valid].reset_index(drop=True)
labels = labels.loc[valid].reset_index(drop=True)

indices = np.random.default_rng(42).choice(
    len(test), size=SAMPLE_SIZE, replace=False
)

texts = test.iloc[indices]["cleaned_text"].fillna("").tolist()
y_true = labels.iloc[indices][LABELS].to_numpy()

thresholds = np.array([
    0.7833304405212402,
    0.7950878739356995,
    0.7935296297073364,
    0.8950498104095459,
    0.7621449828147888,
    0.8502300977706909
])

path = "models/bert"

tokenizer = AutoTokenizer.from_pretrained(
    path, local_files_only=True
)

original = AutoModelForSequenceClassification.from_pretrained(
    path, local_files_only=True
).cpu().eval()

config = AutoConfig.from_pretrained(
    path, local_files_only=True
)

quantized = AutoModelForSequenceClassification.from_config(
    config
).cpu().eval()

quantized = torch.ao.quantization.quantize_dynamic(
    quantized, {nn.Linear}, dtype=torch.qint8
)

quantized.load_state_dict(
    torch.load(
        "models/bert_quantized/model_int8.pt",
        map_location="cpu",
        weights_only=True
    )
)

def evaluate(model, name):
    probabilities = []
    start = time.perf_counter()

    with torch.inference_mode():
        for i in range(0, len(texts), BATCH_SIZE):
            inputs = tokenizer(
                texts[i:i+BATCH_SIZE],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            )

            probs = torch.sigmoid(model(**inputs).logits)
            probabilities.append(probs.cpu().numpy())

            if i % 160 == 0:
                print(f"{name}: {i}/{len(texts)}", flush=True)

    elapsed = time.perf_counter() - start

    probabilities = np.concatenate(probabilities)
    predictions = (probabilities >= thresholds).astype(int)

    metrics = {
        "model": name,
        "samples": len(texts),
        "accuracy": accuracy_score(y_true, predictions),
        "macro_f1": f1_score(y_true, predictions, average="macro", zero_division=0),
        "micro_f1": f1_score(y_true, predictions, average="micro", zero_division=0),
        "macro_precision": precision_score(y_true, predictions, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, predictions, average="macro", zero_division=0),
        "evaluation_seconds": elapsed
    }

    return metrics, predictions

fp32_results, fp32_predictions = evaluate(original, "BERT FP32")
int8_results, int8_predictions = evaluate(quantized, "BERT INT8")

results = pd.DataFrame([fp32_results, int8_results])

agreement = np.mean(
    np.all(fp32_predictions == int8_predictions, axis=1)
)

print("\n===== FINAL RESULTS =====")
print(results.to_string(index=False))
print(f"\nExact prediction agreement: {agreement*100:.2f}%")

output = Path("results/Bert/quantization")
output.mkdir(parents=True, exist_ok=True)

results.to_csv(output / "accuracy_comparison.csv", index=False)

with open(output / "evaluation_details.json", "w") as f:
    json.dump({
        "sample_size": SAMPLE_SIZE,
        "random_seed": 42,
        "batch_size": BATCH_SIZE,
        "cpu_threads": 4,
        "max_length": 128,
        "thresholds": dict(zip(LABELS, thresholds.tolist())),
        "prediction_agreement": float(agreement)
    }, f, indent=2)

print("\nResults saved successfully.")
