# Signals added to the neural model

73,152 impressions of the MIND-small test day. ± is the 95% confidence interval; gains are measured on the same impressions.

| Score | AUC | Gain | MRR | NDCG@5 | NDCG@10 |
|---|---|---|---|---|---|
| Neural model alone | 0.6967 ± 0.0020 |  | 0.3422 | 0.3805 | 0.4418 |
| + match and topic (past data only) | 0.6984 ± 0.0020 | +0.0017 ± 0.0008 | 0.3488 | 0.3869 | 0.4475 |
| + clicks of earlier hours (used by the site) | 0.7215 ± 0.0020 | +0.0248 ± 0.0013 | 0.3653 | 0.4091 | 0.4683 |
| The same, clicks one hour older | 0.7168 ± 0.0020 | +0.0201 ± 0.0012 | 0.3606 | 0.4038 | 0.4633 |

Weights are fitted on half of the readers and applied to the other half, and the other way round. They are fitted on the test day itself, as the neural model has already seen every training day. The signals were chosen on the first half only; on the second half the AUC is 0.6991 (history), 0.7212 (site), 0.7168 (late).

The rows with clicks use what a running site knows: clicks from earlier hours of the same day. The usual MIND test does not allow that, so do not compare them with published results. A site with few readers has few such clicks, and stays near the row without them.
