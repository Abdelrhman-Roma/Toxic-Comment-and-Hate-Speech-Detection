# DeBERTa-v3-small - Additional Analysis



## 1. Error Analysis



- Evaluated on 63,978 valid test comments.

- Calculated False Positives, False Negatives, and error rates for all six labels.

- Extracted 36 misclassified examples for qualitative analysis.

- Identified challenges involving sarcasm, indirect insults, misspellings, contextual ambiguity, and possible annotation inconsistencies.



## 2. LIME Explainability



- Generated individual explanations for all six toxicity labels.

- Selected the highest-confidence true positive example for each label.

- Used 1,000 perturbed samples and up to 10 influential words per explanation.

- Exported six interactive HTML explanations and a combined CSV file.



## 3. Model Efficiency



| Metric | Result |

|---|---:|

| Parameters | 141,899,526 |

| Model weights size | 541.32 MiB |

| GPU | Tesla T4 |

| Precision | FP32 |

| Benchmark samples | 1,000 |

| Batch size | 32 |

| Maximum token length | 128 |

| Inference time | 4.421 seconds |

| Average processing time per comment | 4.421 ms |

| Throughput | 226.19 comments/sec |



## 4. Test Performance



| Metric | Result |

|---|---:|

| Accuracy | 86.53% |

| Macro Precision | 50.40% |

| Macro Recall | 77.82% |

| Macro F1 | 59.85% |

| Micro F1 | 66.42% |

| ROC-AUC | 98.37% |



## 5. Exported Files



- `error_analysis_summary.csv`

- `error_analysis_examples.csv`

- `efficiency_metrics.csv`

- `lime_all_labels.csv`

- `lime_toxic.html`

- `lime_severe_toxic.html`

- `lime_obscene.html`

- `lime_threat.html`

- `lime_insult.html`

- `lime_identity_hate.html`



## 6. Methodology and Limitations



The original trained model and validation-optimized thresholds were reused without retraining. The efficiency benchmark follows the same configuration as ELECTRA-small.



Inference measurements include tokenization and batched prediction. Model size represents uncompressed model weights. Timing results are based on a single benchmark run.



Qualitative error examples and LIME explanations provide local insights and are not necessarily representative of the entire dataset.


