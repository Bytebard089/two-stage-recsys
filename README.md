# Which 10 of 25,612 products should a shopper see?

A two-stage recommender, the design most large shops use, built on a real year of Amazon purchases. Stage 1 narrows Amazon's 25,612 video-game products (games, consoles and accessories) to 150 candidates per shopper. Stage 2 orders those 150 with a ranking model and shows the top 10. The system learns only from purchases before July 2022 and is scored on what 13,963 shoppers bought in the 14 months after.

[**Live demo**](https://two-stage-recsys.streamlit.app) · [Results table](reports/results.md) · [Tuning record](reports/retrieval_tuning.json)

![Demo: for a real test shopper, step 1 pulls 150 products off the shelves into a cart, then the ranker's top 10 land on a display stand with the reasons for each](reports/figures/demo.gif)

## What I found

- The two-stage system doubles ranking quality over the best single method. NDCG@10 is 0.0257 [0.0240, 0.0274] against 0.0130 for the two-tower model alone and 0.0114 for a bestseller list, and it wins in all 1,000 paired bootstrap resamples against every baseline. Its top 50 picks contain 10.0% of what shoppers went on to buy; the bestseller list manages 6.9%.
- A bestseller list is hard to beat. On its own it finds more purchases in its top 50 than any personalised model, because sales in this data move with whatever is new. So stage 1 tops up its own 100 candidates with recent bestsellers, and stage 2 decides between them.
- 43% of the test year's purchases were products with no sales before it, mostly new releases. A bestseller list and ALS (collaborative filtering) score 0% on those because they only know products that already sold. The two-tower model places a product from its description as well as its ID, and the full system finds 3.2% of those purchases in its top 50.
- Less data trained a better model. Training the two-tower model on only the last 3 years lifted validation recall@50 from 4.7% to 6.3% with a quarter of the rows, because what people buy drifts. Every tuning run is in [reports/retrieval_tuning.json](reports/retrieval_tuning.json).

| Method | NDCG@10 [95% CI] | Recall@10 | Recall@50 | Recall@50, new products | Recall@50, older products |
|---|---|---|---|---|---|
| Bestsellers (last 180 days) | 0.0114 [0.0104, 0.0125] | 2.1% | 6.9% | 0.0% | 9.6% |
| Text similarity | 0.0061 [0.0054, 0.0070] | 1.0% | 3.1% | 2.1% | 3.5% |
| ALS | 0.0091 [0.0082, 0.0102] | 1.4% | 3.9% | 0.0% | 5.4% |
| Two-tower (stage 1 alone) | 0.0130 [0.0118, 0.0142] | 2.1% | 6.3% | 2.4% | 7.4% |
| **Two-stage** | **0.0257** [0.0240, 0.0274] | **4.0%** | **10.0%** | **3.2%** | **12.2%** |

Recall@K: share of a shopper's purchases that appear in the top K. NDCG@10 also rewards putting them near the top; 1 is a perfect list. Low absolute numbers are normal here: each shopper buys a few of 25,612 products over a year that the model never saw.

Ablation (the ranker retrained without one group of features): removing recent sales and time on sale costs the most NDCG@10 (−0.0066), then description similarity (−0.0035), the stage-1 score (−0.0023), price, publisher and category (−0.0014), and ALS co-purchase scores (−0.0009).

## How it works

1. The data is the official 5-core timestamp split of [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (Video Games): training up to August 2021, validation to July 2022, test to September 2023. A review counts as a purchase. Each shopper in a period becomes one query: what they bought before it, and what they bought during it.
2. Stage 1 is a two-tower retrieval model in PyTorch ([two_tower.py](src/two_stage_recsys/two_tower.py)). A product is its MiniLM text embedding plus a learned ID vector; a shopper is an attention-weighted pool of their last 50 products with a learned weight per recency position. Training uses in-batch softmax with a half-strength logQ correction (so popular products are not over-punished as negatives), and the ID vector is dropped at random half the time so the model learns to place products from text alone. Scoring the whole catalogue is one matrix multiply, so FAISS was left out.
3. Stage 2 is a LightGBM LambdaRank model ([ranker.py](src/two_stage_recsys/ranker.py)) over 14 features per (shopper, product): stage-1 score and rank, description similarity, ALS score, 30-day, 180-day and all-time sales, time on sale, price and price against the shopper's usual spend, and publisher and category overlap with their history.
4. Each period's models and features use only data from before it starts, so the test-period two-tower model is retrained on the 3 years before July 2022. Amazon's star ratings and review counts are left out: they were crawled in 2023 and include test-year reviews.
5. Every method ranks the full catalogue for every test shopper and never recommends something they already own. Intervals come from 1,000 bootstrap resamples of shoppers, shared across methods so comparisons are paired.

## Run it

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). The whole pipeline takes under 10 minutes and stays under 2 GB of memory on an 8 GB M3 MacBook (stage 1 trains on its GPU through PyTorch MPS).

```bash
uv sync
make prepare    # download (120 MB), build the catalogue, embed every product's text
make retrieval  # train stage 1 for each period, retrieve 150 candidates per shopper
make ranker     # build features, train the ranker and the ablation rankers
make evaluate   # score everything on the test year and write the reports
make demo       # sample 60 test shoppers for the demo (app/demo_data.json)
make app        # the demo, at http://localhost:8501
make test       # tests and lint
```

```
src/two_stage_recsys/  data.py, store.py (prepared data), embed.py, baselines.py, two_tower.py, ranker.py, metrics.py
scripts/               one script per pipeline step
app/                   Streamlit demo; reads only app/demo_data.json
reports/               results, tuning record, figures
tests/                 metrics, baselines, two-tower on synthetic clusters (including an unseen product), ranker features
```

## Limits

- A review stands in for a purchase, and the 5-core data keeps only shoppers and products with at least 5 reviews.
- The catalogue is fixed for the whole test year, including products released during it.
- Stage 1 is retrained once at the start of the test year, not continuously as a live shop would.
- The ablation retrains each ranker once, so differences below about 0.001 NDCG@10 are within noise.

## Data

Amazon Reviews 2023, Hou et al., *Bridging Language and Items for Retrieval and Recommendation* (2024), McAuley Lab, UC San Diego. Downloaded by the scripts, never stored in this repository. Code: MIT licence.
