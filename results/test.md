# Results: test split

9,999 users, one hidden article each, top 10 recommendations. ± is the 95% confidence interval.

| Model | Recall@5 | Recall@10 | NDCG@5 | NDCG@10 | MRR@10 | Diversity | Categories | Novelty | Coverage |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.0000 | 0.0001 ± 0.0002 | 0.0000 | 0.0000 ± 0.0001 | 0.0000 | 0.411 | 7.1 | 13.9 | 85.7% |
| popularity | 0.0077 | 0.0105 ± 0.0020 | 0.0060 | 0.0068 ± 0.0014 | 0.0057 | 0.315 | 5.0 | 4.0 | 0.1% |
| content | 0.0015 | 0.0023 ± 0.0009 | 0.0010 | 0.0013 ± 0.0006 | 0.0010 | 0.087 | 5.7 | 13.8 | 8.3% |
| collaborative | 0.0105 | 0.0230 ± 0.0029 | 0.0068 | 0.0108 ± 0.0016 | 0.0072 | 0.326 | 5.3 | 4.4 | 1.0% |
| als | 0.0148 | 0.0252 ± 0.0031 | 0.0090 | 0.0123 ± 0.0017 | 0.0085 | 0.341 | 6.4 | 5.9 | 3.5% |
| hybrid_no_diversity | 0.0118 | 0.0259 ± 0.0031 | 0.0074 | 0.0118 ± 0.0016 | 0.0077 | 0.303 | 5.3 | 4.5 | 1.3% |
| hybrid | 0.0120 | 0.0253 ± 0.0031 | 0.0074 | 0.0117 ± 0.0016 | 0.0077 | 0.313 | 5.4 | 4.5 | 1.3% |
| hybrid_untuned | 0.0071 | 0.0123 ± 0.0022 | 0.0045 | 0.0062 ± 0.0012 | 0.0044 | 0.286 | 6.9 | 8.4 | 19.3% |

## NDCG@10 compared with hybrid

| Model | Difference | Verdict |
|---|---|---|
| random | -0.0116 ± 0.0016 | worse |
| popularity | -0.0048 ± 0.0013 | worse |
| content | -0.0104 ± 0.0017 | worse |
| collaborative | -0.0009 ± 0.0005 | worse |
| als | +0.0007 ± 0.0019 | no clear difference |
| hybrid_no_diversity | +0.0002 ± 0.0004 | no clear difference |
| hybrid_untuned | -0.0055 ± 0.0018 | worse |
