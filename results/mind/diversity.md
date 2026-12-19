# Accuracy against diversity

The top 10 of the learned ranker, re-ranked for diversity. Impressions with at least 20 articles.

**Chosen on the validation day: MMR, weight 0.2** (most diverse setting that loses at most 2% of NDCG@10).

- NDCG@10 ± is the 95% confidence interval.
- Diversity: average cosine distance between the 10 articles.
- Categories: number of different categories in the 10.

![Accuracy against diversity](diversity.png)

## Validation day, 5,488 impressions

| Method | Weight | NDCG@10 | Diversity | Categories |
|---|---|---|---|---|
| none | 0.0 | 0.2772 ± 0.0078 | 0.3337 | 4.56 |
| MMR | 0.1 | 0.2778 ± 0.0078 | 0.3815 | 4.62 |
| **MMR** | 0.2 | 0.2763 ± 0.0078 | 0.4465 | 4.75 |
| MMR | 0.3 | 0.2703 ± 0.0078 | 0.5091 | 4.97 |
| MMR | 0.4 | 0.2609 ± 0.0078 | 0.5496 | 5.19 |
| MMR | 0.5 | 0.2512 ± 0.0077 | 0.5747 | 5.45 |
| MMR | 0.6 | 0.2420 ± 0.0077 | 0.5912 | 5.75 |
| MMR | 0.7 | 0.2293 ± 0.0077 | 0.6064 | 6.11 |
| MMR, personal | 0.1 | 0.2785 ± 0.0078 | 0.3832 | 4.62 |
| MMR, personal | 0.2 | 0.2761 ± 0.0078 | 0.4458 | 4.76 |
| MMR, personal | 0.3 | 0.2688 ± 0.0078 | 0.5001 | 4.96 |
| MMR, personal | 0.4 | 0.2608 ± 0.0078 | 0.5378 | 5.19 |
| MMR, personal | 0.5 | 0.2519 ± 0.0077 | 0.5609 | 5.44 |
| MMR, personal | 0.6 | 0.2399 ± 0.0077 | 0.5804 | 5.74 |
| MMR, personal | 0.7 | 0.2276 ± 0.0077 | 0.5958 | 6.00 |
| DPP | 0.1 | 0.2722 ± 0.0078 | 0.3722 | 5.06 |
| DPP | 0.2 | 0.2620 ± 0.0078 | 0.4164 | 5.63 |
| DPP | 0.3 | 0.2470 ± 0.0078 | 0.4497 | 6.16 |
| DPP | 0.4 | 0.2304 ± 0.0077 | 0.4711 | 6.55 |
| DPP | 0.5 | 0.2162 ± 0.0077 | 0.4853 | 6.85 |
| DPP | 0.6 | 0.2059 ± 0.0076 | 0.4929 | 7.02 |
| DPP | 0.7 | 0.1977 ± 0.0076 | 0.4953 | 7.14 |

## Test day, 15,000 impressions

| Method | Weight | NDCG@10 | Diversity | Categories |
|---|---|---|---|---|
| none | 0.0 | 0.2767 ± 0.0046 | 0.3773 | 4.85 |
| MMR | 0.1 | 0.2782 ± 0.0046 | 0.4096 | 4.94 |
| **MMR** | 0.2 | 0.2769 ± 0.0046 | 0.4427 | 5.07 |
| MMR | 0.3 | 0.2732 ± 0.0046 | 0.4726 | 5.24 |
| MMR | 0.4 | 0.2679 ± 0.0046 | 0.4960 | 5.43 |
| MMR | 0.5 | 0.2598 ± 0.0046 | 0.5176 | 5.69 |
| MMR | 0.6 | 0.2490 ± 0.0046 | 0.5322 | 5.95 |
| MMR | 0.7 | 0.2363 ± 0.0046 | 0.5472 | 6.21 |
| MMR, personal | 0.1 | 0.2785 ± 0.0046 | 0.4096 | 4.94 |
| MMR, personal | 0.2 | 0.2759 ± 0.0046 | 0.4414 | 5.07 |
| MMR, personal | 0.3 | 0.2724 ± 0.0046 | 0.4688 | 5.24 |
| MMR, personal | 0.4 | 0.2656 ± 0.0046 | 0.4926 | 5.44 |
| MMR, personal | 0.5 | 0.2574 ± 0.0046 | 0.5110 | 5.68 |
| MMR, personal | 0.6 | 0.2464 ± 0.0046 | 0.5275 | 5.89 |
| MMR, personal | 0.7 | 0.2328 ± 0.0046 | 0.5414 | 6.08 |
| DPP | 0.1 | 0.2697 ± 0.0046 | 0.4033 | 5.34 |
| DPP | 0.2 | 0.2590 ± 0.0046 | 0.4357 | 5.76 |
| DPP | 0.3 | 0.2456 ± 0.0046 | 0.4603 | 6.09 |
| DPP | 0.4 | 0.2304 ± 0.0046 | 0.4773 | 6.31 |
| DPP | 0.5 | 0.2165 ± 0.0045 | 0.4874 | 6.42 |
| DPP | 0.6 | 0.2051 ± 0.0045 | 0.4927 | 6.46 |
| DPP | 0.7 | 0.1957 ± 0.0045 | 0.4941 | 6.48 |
