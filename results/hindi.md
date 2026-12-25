# Hindi news: grouping and search

Labels: Google News Hindi edition groups. Threshold chosen on 142 groups, reported on the other 148 (700 headlines). Words only (TF-IDF).

| Word splitting | Pair average precision | F1 | Adjusted Rand | Search Recall@1 | Search Recall@6 |
|---|---|---|---|---|---|
| Default pattern (cuts Hindi words) | 0.256 | 0.362 | 0.358 | 0.736 | 0.878 |
| Hindi-aware pattern (used) | 0.458 | 0.562 | 0.560 | 0.831 | 0.953 |

The site uses the threshold 0.2 instead of 0.125: F1 0.434, precision 0.843, recall 0.292. Every labelled headline belongs to a group; in the live feed most do not, and a lower threshold joins unrelated ones.
