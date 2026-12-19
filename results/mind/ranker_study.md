# Does the ranker memorize articles?

AUC on the validation day, for users that the ranker was not trained on. The ranker was trained on half of the articles.

| Model | Same articles | Other articles |
|---|---|---|
| neural model alone | 0.6748 | 0.6553 |
| free ranker, 50 trees | 0.7097 | 0.6627 |
| free ranker, 200 trees | 0.7197 | 0.6576 |
| limited ranker, 50 trees | 0.6981 | 0.6663 |
| limited ranker, 200 trees | 0.7011 | 0.6653 |
