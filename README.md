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
- Results:results/distilbert_toxic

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
