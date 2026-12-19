# Choosing 10 articles from a whole day

Weights were chosen on the validation day by NDCG@10. ± is the 95% confidence interval.

## Validation day: 5,000 users, 4,325 articles

| Scores | Recall@10 | NDCG@10 | Coverage |
|---|---|---|---|
| popularity | 0.0032 ± 0.0013 | 0.0015 ± 0.0005 | 0.3% |
| 1 content | 0.0099 ± 0.0024 | 0.0048 ± 0.0011 | 40.9% |
| 0.2 collaborative + 0.8 content | 0.0078 ± 0.0021 | 0.0042 ± 0.0011 | 39.2% |
| 0.4 collaborative + 0.6 content | 0.0067 ± 0.0019 | 0.0036 ± 0.0010 | 27.3% |
| 0.6 collaborative + 0.4 content | 0.0064 ± 0.0018 | 0.0034 ± 0.0010 | 19.7% |
| 0.8 collaborative + 0.2 content | 0.0053 ± 0.0017 | 0.0030 ± 0.0009 | 18.2% |
| 1 collaborative | 0.0050 ± 0.0016 | 0.0028 ± 0.0009 | 18.0% |
| 1 neural | 0.0353 ± 0.0044 | 0.0193 ± 0.0025 | 21.4% |
| 0.2 collaborative + 0.8 neural | 0.0279 ± 0.0039 | 0.0129 ± 0.0018 | 21.4% |
| 0.4 collaborative + 0.6 neural | 0.0165 ± 0.0031 | 0.0074 ± 0.0014 | 21.5% |
| 0.6 collaborative + 0.4 neural | 0.0080 ± 0.0021 | 0.0040 ± 0.0010 | 19.3% |
| 0.8 collaborative + 0.2 neural | 0.0059 ± 0.0018 | 0.0031 ± 0.0009 | 17.9% |

## Test day: 5,000 users, 5,369 articles

| Scores | Recall@10 | NDCG@10 | Coverage |
|---|---|---|---|
| popularity | 0.0103 ± 0.0023 | 0.0047 ± 0.0010 | 0.2% |
| 1 content | 0.0037 ± 0.0013 | 0.0021 ± 0.0008 | 35.8% |
| 1 collaborative | 0.0030 ± 0.0013 | 0.0019 ± 0.0008 | 9.7% |
| 1 neural | 0.0307 ± 0.0039 | 0.0168 ± 0.0021 | 18.1% |
| 0.8 collaborative + 0.2 content | 0.0030 ± 0.0013 | 0.0018 ± 0.0007 | 10.2% |
