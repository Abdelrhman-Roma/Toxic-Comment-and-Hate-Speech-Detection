import json
import time
import platform
import torch
from pathlib import Path
from torch import nn
from transformers import AutoConfig, AutoTokenizer
from transformers import AutoModelForSequenceClassification

torch.backends.quantized.engine = "onednn"
torch.set_num_threads(4)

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

comment = "you are a stupid idiot and i hate you."

inputs = tokenizer(
    comment,
    return_tensors="pt",
    truncation=True,
    max_length=128
)

def benchmark(model):
    with torch.inference_mode():
        for _ in range(10):
            model(**inputs)

        start = time.perf_counter()

        for _ in range(100):
            model(**inputs)

        return (time.perf_counter() - start) * 1000 / 100

fp32_ms = benchmark(original)
int8_ms = benchmark(quantized)

results = {
    "device": "CPU",
    "processor": platform.processor(),
    "torch_version": str(torch.__version__),
    "quantization_engine": "onednn",
    "cpu_threads": 4,
    "warmup_iterations": 10,
    "measured_iterations": 100,
    "batch_size": 1,
    "benchmark_comment": comment,
    "includes_tokenization": False,
    "original_latency_ms": fp32_ms,
    "quantized_latency_ms": int8_ms,
    "speedup": fp32_ms / int8_ms,
    "latency_reduction_percent": (1-int8_ms/fp32_ms)*100
}

output = Path("results/Bert/quantization")
output.mkdir(parents=True, exist_ok=True)

with open(output / "speed_comparison.json", "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))
print("Speed benchmark saved successfully.")
