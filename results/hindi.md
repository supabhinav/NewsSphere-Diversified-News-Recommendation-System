# Hindi news: grouping and search

Labels: Google News Hindi edition groups. Threshold chosen on 142 groups, reported on the other 148 (700 headlines). Words only (TF-IDF).

| Word splitting | Pair average precision | F1 | Adjusted Rand | Search Recall@1 | Search Recall@6 |
|---|---|---|---|---|---|
| Default pattern (cuts Hindi words) | 0.256 | 0.362 | 0.358 | 0.736 | 0.878 |
| Hindi-aware pattern (used) | 0.458 | 0.562 | 0.560 | 0.831 | 0.953 |
