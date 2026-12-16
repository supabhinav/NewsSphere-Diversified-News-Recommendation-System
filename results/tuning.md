# Tuning on the validation split

5,000 users.

| Model | Settings | Recall@10 | NDCG@10 | Diversity | Coverage |
|---|---|---|---|---|---|
| Hybrid | n_neighbours=9, alpha=0.5, lambda_div=0.0 | 0.0134 | 0.0079 ± 0.0021 | 0.259 | 14.4% |
| Hybrid | n_neighbours=9, alpha=0.8, lambda_div=0.0 | 0.0144 | 0.0078 ± 0.0020 | 0.294 | 14.6% |
| Hybrid | n_neighbours=9, alpha=1.0, lambda_div=0.0 | 0.0144 | 0.0077 ± 0.0020 | 0.319 | 14.6% |
| Hybrid | n_neighbours=30, alpha=0.5, lambda_div=0.0 | 0.0190 | 0.0104 ± 0.0023 | 0.252 | 11.7% |
| Hybrid | n_neighbours=30, alpha=0.8, lambda_div=0.0 | 0.0196 | 0.0106 ± 0.0023 | 0.306 | 10.8% |
| Hybrid | n_neighbours=30, alpha=1.0, lambda_div=0.0 | 0.0208 | 0.0108 ± 0.0023 | 0.342 | 11.1% |
| Hybrid | n_neighbours=100, alpha=0.5, lambda_div=0.0 | 0.0214 | 0.0119 ± 0.0025 | 0.239 | 5.7% |
| Hybrid | n_neighbours=100, alpha=0.8, lambda_div=0.0 | 0.0242 | 0.0124 ± 0.0024 | 0.310 | 3.1% |
| Hybrid | n_neighbours=100, alpha=1.0, lambda_div=0.0 | 0.0234 | 0.0121 ± 0.0024 | 0.338 | 2.7% |
| Hybrid | n_neighbours=300, alpha=0.5, lambda_div=0.0 | 0.0280 | 0.0149 ± 0.0026 | 0.225 | 4.1% |
| Hybrid | n_neighbours=300, alpha=0.8, lambda_div=0.0 | 0.0312 | 0.0164 ± 0.0028 | 0.304 | 1.1% |
| Hybrid | n_neighbours=300, alpha=1.0, lambda_div=0.0 | 0.0298 | 0.0157 ± 0.0028 | 0.326 | 0.9% |
| Hybrid | n_neighbours=1000, alpha=0.5, lambda_div=0.0 | 0.0262 | 0.0141 ± 0.0026 | 0.225 | 3.3% |
| Hybrid | n_neighbours=1000, alpha=0.8, lambda_div=0.0 | 0.0282 | 0.0147 ± 0.0026 | 0.301 | 0.5% |
| Hybrid | n_neighbours=1000, alpha=1.0, lambda_div=0.0 | 0.0266 | 0.0140 ± 0.0026 | 0.319 | 0.4% |
| Hybrid | n_neighbours=300, alpha=0.8, lambda_div=0.2 | 0.0314 | 0.0165 ± 0.0028 | 0.314 | 1.1% |
| Hybrid | n_neighbours=300, alpha=0.8, lambda_div=0.5 | 0.0298 | 0.0158 ± 0.0028 | 0.339 | 1.1% |
| ALS | factors=32, regularization=10, confidence=10 | 0.0282 | 0.0146 ± 0.0026 | 0.327 | 1.2% |
| ALS | factors=64, regularization=10, confidence=10 | 0.0310 | 0.0148 ± 0.0026 | 0.338 | 1.7% |
| ALS | factors=128, regularization=10, confidence=10 | 0.0336 | 0.0162 ± 0.0027 | 0.346 | 2.4% |
| ALS | factors=64, regularization=100, confidence=10 | 0.0292 | 0.0150 ± 0.0027 | 0.332 | 1.3% |
| ALS | factors=64, regularization=10, confidence=2 | 0.0274 | 0.0149 ± 0.0028 | 0.338 | 0.9% |
| ALS | factors=64, regularization=10, confidence=40 | 0.0268 | 0.0136 ± 0.0025 | 0.339 | 2.7% |
| ALS | factors=32, regularization=100, confidence=2 | 0.0278 | 0.0123 ± 0.0022 | 0.319 | 0.2% |
| ALS | factors=128, regularization=100, confidence=40 | 0.0326 | 0.0166 ± 0.0028 | 0.341 | 3.1% |
