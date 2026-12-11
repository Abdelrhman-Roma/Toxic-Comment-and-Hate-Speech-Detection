\# ELECTRA-small — Additional Analysis



\## Overview



Additional evaluation of the previously trained ELECTRA-small model without retraining. The original test metrics were successfully reproduced using 63,978 test samples and the existing optimized thresholds.



\## Error Analysis



\- Quantitative analysis of false positives and false negatives across all six labels.

\- Qualitative review of 36 misclassified examples.

\- Threat has the highest false negative rate (53.08%), followed by identity hate (36.80%).

\- Potential weaknesses include indirect insults, sarcasm, misspellings, overlapping labels, and ambiguous dataset annotations.



\## LIME Explainability



LIME explanations were generated for all six labels using 1,000 perturbations per selected example.



Each explanation uses a high-confidence true positive sample and identifies influential words supporting or opposing the selected label.



\## Efficiency Results



| Metric | Value |

|---|---:|

| Parameters | 13,550,342 |

| Model weights size | 51.71 MiB |

| Inference time | 1.2903 seconds |

| Average time per comment | 1.2903 ms |

| Throughput | 775 comments/sec |

| GPU | Tesla T4 |

| Precision | FP32 |

| Benchmark samples | 1,000 |

| Batch size | 32 |

| Maximum token length | 128 |



\## Limitations



\- Inference speed is based on one warmed-up benchmark run.

\- Error examples are selected samples, not a representative random sample.

\- Proposed causes of misclassification are hypotheses rather than experimentally confirmed causes.

\- LIME provides local explanations rather than global model explanations.



\## Conclusion



ELECTRA-small provides fast inference and a compact model size, but struggles with minority labels, particularly threat detection.

