# MIND-small: test split

73,152 impressions. ± is the 95% confidence interval.

| Model | AUC | MRR | NDCG@5 | NDCG@10 | AUC, only new articles clicked |
|---|---|---|---|---|---|
| random | 0.5008 ± 0.0022 | 0.2189 | 0.2239 | 0.2868 ± 0.0022 | 0.4959 |
| popularity | 0.5799 ± 0.0021 | 0.2625 | 0.2758 | 0.3385 ± 0.0024 | 0.6635 |
| content | 0.5557 ± 0.0023 | 0.2569 | 0.2684 | 0.3359 ± 0.0023 | 0.6091 |
| als | 0.5279 ± 0.0022 | 0.2396 | 0.2493 | 0.3104 ± 0.0023 | 0.4966 |
| hybrid | 0.5539 ± 0.0023 | 0.2494 | 0.2585 | 0.3273 ± 0.0023 | 0.5946 |
| neural | 0.6627 ± 0.0021 | 0.3140 | 0.3463 | 0.4105 ± 0.0024 | 0.6197 |
| ranker | 0.6698 ± 0.0021 | 0.3190 | 0.3536 | 0.4170 ± 0.0024 | 0.6523 |

## AUC compared with ranker

| Model | Difference |
|---|---|
| random | -0.1690 ± 0.0030 |
| popularity | -0.0899 ± 0.0026 |
| content | -0.1141 ± 0.0026 |
| als | -0.1419 ± 0.0029 |
| hybrid | -0.1159 ± 0.0026 |
| neural | -0.0071 ± 0.0008 |

## What the ranker relies on

| Feature | Share of total gain |
|---|---|
| neural | 49.8% |
| subcategory_share | 15.3% |
| recent_click_rate | 10.0% |
| candidates | 6.0% |
| click_rate | 4.7% |
| content | 4.6% |
| neural_cosine | 2.8% |
| history_length | 2.6% |
| category_share | 2.4% |
| als | 1.8% |
