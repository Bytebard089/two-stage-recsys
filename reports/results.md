# Results on the test year

13,963 shoppers, 43,249 purchases, 43% of them games with no sales before the test year.

| Method | NDCG@10 [95% CI] | Recall@10 | Recall@50 | Recall@50, new games | Recall@50, existing games |
|---|---|---|---|---|---|
| Popularity | 0.0114 [0.0104, 0.0125] | 0.0213 | 0.0694 | 0.0000 | 0.0957 |
| Text similarity | 0.0061 [0.0054, 0.0070] | 0.0095 | 0.0311 | 0.0210 | 0.0353 |
| ALS | 0.0091 [0.0082, 0.0102] | 0.0136 | 0.0386 | 0.0000 | 0.0545 |
| Two-tower | 0.0130 [0.0118, 0.0142] | 0.0208 | 0.0628 | 0.0236 | 0.0743 |
| Two-stage (two-tower + ranker) | 0.0257 [0.0240, 0.0274] | 0.0398 | 0.1002 | 0.0316 | 0.1224 |

## Ablation: the ranker retrained without one feature group

| Removed | NDCG@10 | Change |
|---|---|---|
| retrieval | 0.0234 | -0.0023 |
| text similarity | 0.0221 | -0.0035 |
| co-purchase (ALS) | 0.0248 | -0.0009 |
| popularity and age | 0.0191 | -0.0066 |
| shopper and game context | 0.0242 | -0.0014 |
