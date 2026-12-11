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

