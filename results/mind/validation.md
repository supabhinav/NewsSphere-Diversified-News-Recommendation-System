# MIND-small: validation split

9,003 impressions. ± is the 95% confidence interval.

The ranker was trained on other users of this same day, so its result here is too good. See ranker_study.md for a fair check and test.md for the final result.

| Model | AUC | MRR | NDCG@5 | NDCG@10 | AUC, only new articles clicked |
|---|---|---|---|---|---|
| random | 0.4972 ± 0.0061 | 0.2033 | 0.2042 | 0.2622 ± 0.0062 | 0.5102 |
| popularity | 0.5680 ± 0.0060 | 0.2435 | 0.2500 | 0.3115 ± 0.0066 | 0.7421 |
| content | 0.5761 ± 0.0063 | 0.2516 | 0.2656 | 0.3237 ± 0.0066 | 0.6278 |
| als | 0.5305 ± 0.0061 | 0.2268 | 0.2311 | 0.2922 ± 0.0065 | 0.4703 |
| hybrid | 0.5726 ± 0.0062 | 0.2408 | 0.2513 | 0.3120 ± 0.0065 | 0.6133 |
| neural | 0.6601 ± 0.0059 | 0.3058 | 0.3288 | 0.3918 ± 0.0070 | 0.6730 |
| ranker | 0.6832 ± 0.0056 | 0.3193 | 0.3460 | 0.4081 ± 0.0070 | 0.7331 |

## AUC compared with ranker

| Model | Difference |
|---|---|
| random | -0.1860 ± 0.0083 |
| popularity | -0.1152 ± 0.0071 |
| content | -0.1071 ± 0.0071 |
| als | -0.1527 ± 0.0079 |
| hybrid | -0.1106 ± 0.0071 |
| neural | -0.0231 ± 0.0034 |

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
