import json
import torch
from pathlib import Path
from torch import nn
from transformers import AutoModelForSequenceClassification

torch.backends.quantized.engine = "onednn"

original_path = Path("models/bert")
quantized_path = Path("models/bert_quantized")
results_path = Path("results/Bert/quantization")

quantized_path.mkdir(parents=True, exist_ok=True)
results_path.mkdir(parents=True, exist_ok=True)

model = AutoModelForSequenceClassification.from_pretrained(
    original_path, local_files_only=True
).cpu().eval()

quantized = torch.ao.quantization.quantize_dynamic(
    model, {nn.Linear}, dtype=torch.qint8
)

output = quantized_path / "model_int8.pt"
torch.save(quantized.state_dict(), output)

original_size = (original_path / "model.safetensors").stat().st_size / 1024**2
quantized_size = output.stat().st_size / 1024**2

results = {
    "method": "Dynamic INT8 Quantization",
    "engine": "onednn",
    "torch_version": str(torch.__version__),
    "quantized_linear_layers": sum(
        isinstance(m, torch.ao.nn.quantized.dynamic.Linear)
        for m in quantized.modules()
    ),
    "original_size_mib": original_size,
    "quantized_size_mib": quantized_size,
    "size_reduction_percent": (1-quantized_size/original_size)*100
}

with open(results_path / "size_comparison.json", "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))
print("Quantization completed successfully.")
