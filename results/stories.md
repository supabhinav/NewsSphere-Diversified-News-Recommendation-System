# Grouping live articles into stories

Labels: Google News's own groups of reports of one event by different publishers. Settings chosen on 536 groups (2628 headlines), reported on the other 580 groups (2806 headlines), all clustered together.

| Similarity | Pair average precision | Precision | Recall | F1 | Adjusted Rand |
|---|---|---|---|---|---|
| Words (TF-IDF) | 0.441 | 0.595 | 0.602 | 0.598 | 0.598 |
| Article vectors (neural (roberta-base)) | 0.261 | 0.197 | 0.547 | 0.290 | 0.288 |
| Both (chosen) | 0.504 | 0.602 | 0.653 | 0.627 | 0.626 |
| Both (used by the site) | 0.505 | 0.622 | 0.643 | 0.632 | 0.632 |

Chosen: text weight 0.7, threshold 0.3. Used by the site: 0.8 and 0.25 (TEXT_WEIGHT and THRESHOLD in backend/stories.py); see there if they differ.
Precision, recall and F1 are over pairs of headlines: is a pair put in the same story exactly when Google News put it in the same group?
