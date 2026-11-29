# Toxic-Comment-and-Hate-Speech-Detection
NLP project for detecting toxic comments and hate speech using Machine Learning, Deep Learning, and pretrained Transformer models.

## ALBERT (albert-base-v2)
- Notebook: [notebooks/03_ALBERT.ipynb](notebooks/03_ALBERT%20%20.ipynb)
- Saved model: [Download from Google Drive](https://drive.google.com/drive/folders/1qyEWxuX2_fmmhOOyAcXkDYU1_DpcT1Bv?usp=sharing)

| Test metric | Baseline | ALBERT |
|---|---|---|
| Micro F1 | 0.62 | 0.68 |
| Macro F1 | 0.47 | 0.53 |
| Macro Recall | 0.38 | 0.51 |
| Size (MB) | 4.2 | 46.8 |
| ms per comment (baseline on CPU, ALBERT on GPU) | 0.10 | 8.47 |

![ALBERT vs Baseline](results/figures/albert_vs_baseline.png)
