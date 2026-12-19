# Grouping live articles into stories

Labels: Google News's own groups of reports of one event by different publishers. Settings chosen on 536 groups (2628 headlines), reported on the other 580 groups (2806 headlines), all clustered together.

| Similarity | Pair average precision | Precision | Recall | F1 | Adjusted Rand |
|---|---|---|---|---|---|
| Words (TF-IDF) | 0.441 | 0.595 | 0.602 | 0.598 | 0.598 |
| Article vectors (neural (distilbert-base-uncased)) | 0.218 | 0.139 | 0.547 | 0.221 | 0.220 |
| Both (chosen) | 0.496 | 0.598 | 0.632 | 0.614 | 0.614 |

Chosen: text weight 0.8, threshold 0.25 (TEXT_WEIGHT and THRESHOLD in backend/stories.py).
Precision, recall and F1 are over pairs of headlines: is a pair put in the same story exactly when Google News put it in the same group?
