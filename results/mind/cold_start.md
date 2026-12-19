# Cold start

Each test user's history is hidden except for their three most read categories, which stand in for the topics a new user picks at sign-up. `neural_k` uses the k most recent real clicks.

Topic weight chosen on the validation day: 0.5.

| Method | AUC | Impressions |
|---|---|---|
| popularity | 0.5796 ± 0.0022 | 70,938 |
| topic_popularity | 0.6127 ± 0.0021 | 70,938 |
| neural_seeded | 0.6160 ± 0.0021 | 70,938 |
| neural_1 | 0.5988 ± 0.0022 | 70,938 |
| neural_3 | 0.6306 ± 0.0022 | 70,938 |
| neural_5 | 0.6428 ± 0.0021 | 70,938 |
| neural_10 | 0.6551 ± 0.0021 | 70,938 |
| neural_all | 0.6656 ± 0.0021 | 70,938 |
