# Toxic-Comment-and-Hate-Speech-Detection
NLP project for detecting toxic comments and hate speech using Machine Learning, Deep Learning, and pretrained Transformer models.

## ALBERT (albert-base-v2)
- Notebook: [notebooks/03_ALBERT.ipynb](notebooks/04_ALBERT.ipynb)
- Saved model: [Download from Google Drive](https://drive.google.com/drive/folders/1qyEWxuX2_fmmhOOyAcXkDYU1_DpcT1Bv?usp=sharing)

| Test metric | Baseline | ALBERT |
|---|---|---|
| Micro F1 | 0.62 | 0.68 |
| Macro F1 | 0.47 | 0.53 |
| Macro Recall | 0.38 | 0.51 |
| Size (MB) | 4.2 | 46.8 |
| ms per comment (baseline on CPU, ALBERT on GPU) | 0.10 | 8.47 |

![ALBERT vs Baseline](results/figures/albert_vs_baseline.png)

## DistilBERT (distilbert-base-uncased)

- Notebook: [notebooks/03_DistilBERT.ipynb](notebooks/03_DistilBERT.ipynb)
- Thresholds: [results/thresholds.json](results/thresholds.json)
- Model:  [Saved model: [Download from Hugging Face](https://huggingface.co/janaamr/distilbert-toxic)

| Test metric | Baseline | DistilBERT |
|---|---|---|
| macro F1 | 0.466 | 0.602 |
| micro F1 | 0.618 | 0.668 |
| macro recall | 0.379 | 0.787 |
| ROC-AUC (macro) | 0.973 | 0.985 |

Full metrics are in results/metrics, and figures (confusion matrices, LIME) are in results/figures.



## ELECTRA-small (google/electra-small-discriminator)

- Notebook: [ELECTRA-small Notebook](notebooks/electra-small-toxic-classification.ipynb)
- Saved model: [Download from Google Drive](https://drive.google.com/file/d/168yRBCqLWEDMoGNO3LtIxnL3lqk6Xfls/view?usp=sharing)
- Results: [ELECTRA Results](results/ELECTRA)

### Hyperparameter Experiments

| Experiment | Learning Rate | Batch Size/GPU | Epochs | Validation Macro F1 | ROC-AUC | Time (min) |
|---|---|---|---|---|---|---|
| Experiment 1 | 2e-5 | 32 | 2 | 0.4565 | 0.9780 | 9.99 |
| Experiment 2 | 5e-5 | 32 | 2 | 0.4798 | 0.9794 | 10.07 |
| Experiment 3 | 5e-5 | 32 | 3 | 0.4892 | 0.9837 | 15.36 |

### Best Model Configuration

- Learning rate: 5e-5
- Batch size per GPU: 32
- Effective batch size: 64
- Epochs: 3
- Maximum sequence length: 128
- Hardware: 2 × NVIDIA Tesla T4 GPUs
- Model parameters: 13,550,342
- Best experiment training time: 15.36 minutes
- Total training time across experiments: 35.42 minutes

### Final Test Performance

Evaluated on 63,978 labeled test samples.

| Test Metric | Default Threshold | Optimized Thresholds |
|---|---|---|
| Accuracy (Exact Match) | 0.8672 | 0.8584 |
| Macro Precision | 0.4692 | 0.4232 |
| Macro Recall | 0.5130 | 0.7330 |
| Macro F1 | 0.4336 | 0.5250 |
| Micro F1 | 0.6562 | 0.6438 |
| ROC-AUC | 0.9778 | 0.9778 |

### Key Findings

- Experiment 3 achieved the highest validation Macro F1 before threshold optimization.
- Class-specific threshold optimization improved test Macro F1 by 9.14 percentage points and Macro Recall by 22 percentage points.
- Threshold optimization slightly reduced accuracy, precision, and Micro F1.
- LIME was used to explain an individual toxicity prediction.
- Class imbalance remains a limitation, particularly for threat and severe toxicity detection.

### Results and Visualizations

- [Experiment Results](results/ELECTRA/electra_experiments.csv)
- [Final Test Results](results/ELECTRA/electra_final_test_results.csv)
- [Classification Report](results/ELECTRA/electra_classification_report.csv)
- [Optimized Thresholds](results/ELECTRA/electra_thresholds.json)
- [Experiment Comparison](results/ELECTRA/electra_experiments_comparison.png)
- [Confusion Matrices](results/ELECTRA/electra_confusion_matrices.png)
- [LIME Explanation](results/ELECTRA/electra_lime_explanation.png)

---

## ToxiGuard AI - BERT GUI and REST API

ToxiGuard AI is an interactive toxic comment detection application powered by the project's fine-tuned BERT model. It provides a Streamlit graphical user interface connected to a FastAPI REST API.

### Features

- Real-time multi-label toxicity classification.
- Six toxicity categories with individual probability scores.
- Validation-optimized classification thresholds.
- Interactive probability versus threshold visualization.
- Inference time measurement.
- Session-based analysis history.
- Input validation and API error handling.
- Interactive Swagger API documentation.
- Responsive dark-themed interface.

### System Architecture

```text
User
  |
  v
Streamlit Frontend (Port 8501)
  |
  | HTTP / JSON
  v
FastAPI Backend (Port 8000)
  |
  v
Original Text Preprocessing
  |
  v
BERT Tokenizer (128 tokens)
  |
  v
Fine-tuned BERT Model
  |
  v
Sigmoid Probabilities
  |
  v
Optimized Classification Thresholds
  |
  v
Prediction Results
```

### Supported Toxicity Categories

| Category | Optimized Threshold |
|---|---:|
| Toxic | 78.33% |
| Severe Toxic | 79.51% |
| Obscene | 79.35% |
| Threat | 89.50% |
| Insult | 76.21% |
| Identity Hate | 85.02% |

### Model Integration

The application uses the existing fine-tuned BERT model without additional training.

The original project preprocessing is preserved:

- HTML tag removal.
- URL removal.
- Lowercase conversion.
- Extra whitespace removal.

The tokenizer uses a maximum sequence length of 128 tokens with truncation enabled. Sigmoid activation generates independent probabilities for each category, which are compared against the validation-optimized thresholds.

The model is loaded once during backend startup.

### Application Structure

```text
backend/
    __init__.py
    main.py
    predictor.py

frontend/
    app.py

.streamlit/
    config.toml

models/
    bert/
        config.json
        model.safetensors
        tokenizer.json
        tokenizer_config.json

requirements-app.txt
```

### Installation

Python 3.13 was used during local development.

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install the application dependencies:

```powershell
python -m pip install -r requirements-app.txt
```

### Model Setup

Obtain the fine-tuned BERT model files from the project team and place them inside `models/bert/`.

Required files:

- config.json
- model.safetensors
- tokenizer.json
- tokenizer_config.json

The model weights are excluded from Git because of their large size.

The optimized thresholds are loaded from:

`results/Bert/best_thresholds (1).json`

### Running the Application

Open two terminals with the virtual environment activated.

Terminal 1 - Start FastAPI:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 - Start Streamlit:

```powershell
python -m streamlit run frontend/app.py
```

Application URLs:

- GUI: http://127.0.0.1:8501
- API: http://127.0.0.1:8000
- Swagger documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

### REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | API information |
| GET | /health | API and model availability |
| POST | /predict | Analyze a comment |
| GET | /docs | Interactive API documentation |

Example prediction request:

```json
{
    "comment": "You are a wonderful person."
}
```

The response includes the model name, toxicity status, detected categories, individual probabilities, optimized thresholds, and inference time.

### Testing and Validation

| Test | Result |
|---|---|
| Normal comment | Passed |
| Toxic comment | Passed |
| Empty input | Passed |
| Whitespace-only input | Passed |
| Special characters | Passed |
| Long comment | Passed |
| Input exceeding 10,000 characters | Passed |
| Direct predictor and API consistency | Passed |
| Original preprocessing consistency | Passed |
| GUI analysis history | Passed |
| GUI clear functionality | Passed |
| Backend restart and GUI recovery | Passed |
| Missing model handling | Passed |

All seven API input validation tests passed successfully.

The original preprocessing, label order, tokenization settings, sigmoid activation, and thresholding logic were verified against the original notebooks.

### Limitations

- Comments exceeding 128 tokens are truncated.
- Predictions may contain false positives and false negatives.
- Sarcasm, context, and implicit toxicity remain challenging.
- The application is intended for local demonstration and educational purposes.
- Dataset-level comparison against saved test probabilities was deferred because the original test dataset was unavailable locally.
- Fresh-environment dependency installation and GUI offline error handling require additional verification.
- Model predictions should support, not replace, human moderation decisions.


## Real-Time Toxicity Detection (Bonus)

ToxiGuard AI supports two analysis modes:

- Manual Analysis: Submit a comment using the Analyze Comment button.
- Live Analysis: Automatically classify text as the user types.

### Live Analysis Features

- Automatic predictions without pressing Enter.
- 500 ms debounce to reduce unnecessary API requests.
- Real-time toxicity scores for all six categories.
- Integration with the existing FastAPI prediction endpoint.
- Optimized BERT classification thresholds.
- Automatic prediction reset when the input is cleared.
- Analysis history reserved for manually submitted comments.

### Functional Testing

- Normal comment: 0/6 categories detected.
- Toxic comment: 4/6 categories detected.
- Clear button: Successfully reset input and predictions.
- Manual mode: Original prediction functionality preserved.

Live analysis uses the existing fine-tuned BERT model without retraining.

## Multi-Model Deployment (Bonus)

ToxiGuard AI supports two independently fine-tuned models:

| Model | Weight Size (MiB) | Role |
|---|---:|---|
| BERT | 417.68 | Primary model |
| ALBERT | 44.59 | Lightweight alternative |

Both models are loaded once during FastAPI startup.
Each uses its own tokenizer, weights and optimized thresholds.

Both models support manual and real-time analysis.

### API Model Selection

POST /predict accepts a comment and an optional model field.

Example JSON request:

    {"comment": "You are a wonderful person.", "model": "ALBERT"}

Supported models: BERT and ALBERT.
BERT is the default model.

GET /health reports the availability of both models.

The GUI supports model selection, model-specific probabilities,
thresholds, inference latency and model-aware analysis history.

Switching models clears previous predictions.

## Dynamic INT8 Quantization (Bonus)

The fine-tuned BERT model was optimized using PyTorch
dynamic INT8 quantization with the oneDNN backend.

74 linear layers were quantized.
The original FP32 model was preserved.
No additional training was required.

### Model Size and CPU Speed

| Metric | FP32 | INT8 |
|---|---:|---:|
| Checkpoint size (MiB) | 417.68 | 173.09 |
| CPU inference latency (ms) | 29.47 | 10.82 |

- Size reduction: 58.56%
- Latency reduction: 63.30%
- Inference speedup: 2.72x

Benchmark configuration:
- CPU threads: 4
- Warm-up iterations: 10
- Measured iterations: 100
- Batch size: 1
- Tokenization and API overhead excluded

### Classification Performance

Both models were evaluated on the same randomly selected
2,000 labeled test comments with random seed 42,
batch size 16, maximum length 128 and identical thresholds.

| Metric | FP32 | INT8 |
|---|---:|---:|
| Exact-match accuracy | 0.8780 | 0.9010 |
| Macro F1 | 0.6800 | 0.6923 |
| Micro F1 | 0.6985 | 0.7323 |
| Macro precision | 0.5908 | 0.6895 |
| Macro recall | 0.8434 | 0.7218 |
| Evaluation time (seconds) | 188.57 | 67.35 |

Exact prediction agreement across all six labels: 91.40%.

### Interpretation and Limitations

Quantization reduced checkpoint size and CPU latency.
Accuracy, F1 and precision increased on the evaluated sample,
while recall decreased.

The evaluation used 2,000 comments, not the complete test set.
The results do not establish an overall accuracy improvement.

Checkpoint sizes compare different serialization formats.
Performance may vary across hardware and software versions.

Numerical agreement with the original notebook's saved
FP32 predictions has not been independently verified.

Quantization remains a separate optimization experiment.
The deployed application uses original BERT and ALBERT.

### Reproduction Scripts

Run from the repository root:

    python scripts/quantize_bert.py
    python scripts/benchmark_quantization.py
    python scripts/evaluate_quantization.py

The evaluation script requires the original processed
test dataset and test labels at the configured paths.

Saved results: results/Bert/quantization/

Model checkpoints are excluded from Git
and must be obtained separately.

