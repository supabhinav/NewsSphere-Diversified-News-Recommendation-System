# Pretrained language model (GPU)

News encoder: distilbert-base-uncased, fine-tuned on a T4 GPU with notebooks/train_on_gpu.ipynb. Scored here on the test day (73,152 impressions); ± is a 95% confidence interval.

| Model | AUC | MRR | NDCG@5 | NDCG@10 |
|---|---|---|---|---|
| Popularity | 0.5799 ± 0.0021 | 0.2625 | 0.2758 | 0.3385 |
| Neural, words learned from MIND | 0.6627 ± 0.0021 | 0.3140 | 0.3463 | 0.4105 |
| Neural + LightGBM ranker | 0.6698 ± 0.0021 | 0.3190 | 0.3536 | 0.4170 |
| Neural, distilbert-base-uncased | 0.6844 ± 0.0020 | 0.3330 | 0.3688 | 0.4312 |
| Neural, distilbert-base-uncased + LightGBM ranker | 0.6879 ± 0.0020 | 0.3337 | 0.3711 | 0.4322 |

AUC gain over the earlier neural model, on the same impressions: +0.0216 ± 0.0015.

AUC gain of the ranker over distilbert-base-uncased alone: +0.0035 ± 0.0007.
