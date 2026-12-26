# 🎬 Movie Recommendation Tool

[![CI](https://github.com/AryanJoshi00/Movie-Recommendation-Tool/actions/workflows/ci.yml/badge.svg)](https://github.com/AryanJoshi00/Movie-Recommendation-Tool/actions/workflows/ci.yml)

**[▶ Live demo](https://movie-recommender-aryanjoshi.streamlit.app/)** (free hosting: it may take a minute to wake up)

Type a movie title, get similar movies, each with a reason. Built on MovieLens ratings with
pandas, NumPy, scikit-learn and Streamlit, and measured offline against a popularity baseline.

## The problem

Given **one** movie someone likes, which four should they watch next? This started as a
correlation recommender (`pandas` rating correlations, a title box, top 4). That version has
three weaknesses:

1. A correlation computed from a handful of shared raters is mostly noise.
2. A typo in the title gives nothing back.
3. Nothing says whether the recommendations are any good.

This version keeps the original method as a baseline and addresses all three.

## Method

| Model | How it scores "movie B, given movie A" |
|---|---|
| Popularity (baseline) | Number of users who liked B. Ignores A. |
| Pearson correlation (original idea) | Correlation of A's and B's ratings over users who rated both. |
| Item-kNN | Cosine similarity between the sets of users, shrunk when few users overlap. |
| Matrix factorisation | Implicit-feedback ALS (Hu, Koren, Volinsky 2008), written in NumPy. |
| Content | TF-IDF cosine of genres and viewer tags, damped by the gap in release years. |
| Hybrid with popularity | Weighted sum of item-kNN, ALS, content and popularity. |
| Hybrid without popularity | The same without the popularity term. |

Typed titles are matched with character n-grams plus edit similarity, so `toy stroy`,
`matrix`, `se7en`, `amelie` and `rocky 2` all resolve. Titles with fewer than 5 ratings fall
back to genres, tags and release year, and the app says so.

## Evaluation

- **Split:** each user's ratings are ordered by time. Oldest 70% train, next 10% validation,
  newest 20% test. Every setting and blend weight is chosen on validation NDCG@10. The models
  are then refitted on train + validation and scored once on test.
- **Hit:** a movie the user rated 4★ or higher in the held-out period.
- **Single title** protocol: recommend from one liked movie (what the app does), up to 3 seed
  movies per user, averaged per user.
- **Whole history** protocol: recommend from everything the user liked (the usual benchmark).
- Movies the user had already rated are never recommended. Tags a user attached to a
  held-out movie are removed before training, so test data does not leak into content features.

## Results

Measured on the newest 20% of each user's ratings. ml-latest-small: 100,836 ratings,
610 users. ml-1m: 1,000,209 ratings, 6,040 users.
Every setting was chosen on validation data.

| NDCG@10 on the test split | ml-latest-small | ml-1m |
|---|---:|---:|
| Whole history: hybrid vs popularity | 0.1195 vs 0.0729 (**+64%**) | 0.1339 vs 0.0903 (**+48%**) |
| Whole history: hybrid vs original correlation | 0.1195 vs 0.0802 (**+49%**) | 0.1339 vs 0.0363 (**+269%**) |
| Single title: unrestricted hybrid vs popularity | 0.0867 vs 0.0731 (**+19%**) | 0.0986 vs 0.0903 (**+9%**) |
| Single title: Similar movies vs popularity | 0.0556 vs 0.0731 (**-24%**) | 0.0662 vs 0.0903 (**-27%**) |
| Single title: Similar movies vs original correlation | 0.0556 vs 0.0331 (**+68%**) | 0.0662 vs 0.0178 (**+271%**) |

### What the numbers say

- **With a user's history, the hybrid is clearly best.** Over the best single model on validation
  it adds +0.0066 (95% interval +0.0002 to +0.0129) on latest-small and
  +0.0104 (95% interval +0.0084 to +0.0124) on ml-1m. The gain is real but small.
- **From one title, popularity is hard to beat.** The best-scoring blend leans on popularity
  (ALS 0.4, popularity 0.6 on latest-small), and it recommends nearly
  the same films whatever you type: 1.6% of the
  catalogue appears in its top 4.
- **So the app's default is not the highest scorer.** *Similar movies* ignores popularity and gives
  genres, tags and year at least 40% of the weight (item-kNN 0.6, content 0.4 on latest-small).
  It predicts the next watch worse than the popularity baseline, but reaches 57%
  genre overlap with the title you typed, against 17% for popularity, and it
  shows 19.5% of the catalogue against
  0.6%. The unrestricted blend is in the
  app as *Best next-watch predictor*.
- The *Similar movies* rule was added after a first evaluation run, because the best-scoring blend
  suggested Forrest Gump for almost everything. The 40% floor is a judgement call; the weights
  within it were chosen on validation.

### Whole history, top 10

**ml-latest-small**

| Model | precision@10 | recall@10 | NDCG@10 | coverage@10 |
|---|---:|---:|---:|---:|
| Popularity (baseline) | 0.0553 | 0.0490 | 0.0729 | 1.2% |
| Pearson correlation (original idea) | 0.0632 | 0.0505 | 0.0802 | 4.2% |
| Content (genres, tags, year) | 0.0173 | 0.0226 | 0.0251 | 15.5% |
| Item-kNN | 0.0837 | 0.0821 | 0.1057 | 6.2% |
| Matrix factorisation (ALS) | 0.0859 | 0.0891 | 0.1130 | 6.4% |
| **Similar movies** (hybrid, app default) | 0.0837 | 0.0906 | 0.1117 | 8.7% |
| Hybrid, unrestricted | 0.0924 | 0.0955 | 0.1195 | 7.2% |

**ml-1m**

| Model | precision@10 | recall@10 | NDCG@10 | coverage@10 |
|---|---:|---:|---:|---:|
| Popularity (baseline) | 0.0793 | 0.0478 | 0.0903 | 3.2% |
| Pearson correlation (original idea) | 0.0326 | 0.0204 | 0.0363 | 25.8% |
| Content (genres, tags, year) | 0.0309 | 0.0277 | 0.0386 | 40.0% |
| Item-kNN | 0.1010 | 0.0810 | 0.1235 | 14.5% |
| Matrix factorisation (ALS) | 0.1031 | 0.0880 | 0.1270 | 20.4% |
| **Similar movies** (hybrid, app default) | 0.0850 | 0.0776 | 0.1070 | 27.8% |
| Hybrid, unrestricted | 0.1093 | 0.0907 | 0.1339 | 16.0% |

### Single title, top 4 and top 10

**ml-latest-small**

| Model | precision@4 | recall@4 | NDCG@4 | coverage@4 | genre match@4 | precision@10 | recall@10 | NDCG@10 | coverage@10 | genre match@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity (baseline) | 0.0707 | 0.0245 | 0.0779 | 0.6% | 17.5% | 0.0555 | 0.0491 | 0.0731 | 1.2% | 16.3% |
| Pearson correlation (original idea) | 0.0393 | 0.0168 | 0.0417 | 0.1% | 15.7% | 0.0210 | 0.0245 | 0.0331 | 0.1% | 14.7% |
| Content (genres, tags, year) | 0.0155 | 0.0046 | 0.0174 | 19.4% | 77.9% | 0.0154 | 0.0133 | 0.0187 | 34.0% | 80.1% |
| Item-kNN | 0.0558 | 0.0222 | 0.0587 | 16.5% | 29.6% | 0.0493 | 0.0502 | 0.0627 | 27.2% | 26.7% |
| Matrix factorisation (ALS) | 0.0464 | 0.0228 | 0.0514 | 22.8% | 30.3% | 0.0404 | 0.0480 | 0.0556 | 35.9% | 27.8% |
| **Similar movies** (hybrid, app default) | 0.0498 | 0.0205 | 0.0533 | 19.5% | 56.7% | 0.0425 | 0.0452 | 0.0556 | 33.8% | 54.0% |
| Hybrid, unrestricted | 0.0802 | 0.0299 | 0.0870 | 1.6% | 18.6% | 0.0662 | 0.0655 | 0.0867 | 4.8% | 18.2% |

**ml-1m**

| Model | precision@4 | recall@4 | NDCG@4 | coverage@4 | genre match@4 | precision@10 | recall@10 | NDCG@10 | coverage@10 | genre match@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity (baseline) | 0.0904 | 0.0224 | 0.0944 | 2.1% | 14.9% | 0.0793 | 0.0478 | 0.0903 | 3.2% | 14.1% |
| Pearson correlation (original idea) | 0.0163 | 0.0044 | 0.0173 | 31.6% | 23.6% | 0.0158 | 0.0100 | 0.0178 | 32.0% | 22.6% |
| Content (genres, tags, year) | 0.0373 | 0.0114 | 0.0406 | 36.5% | 94.8% | 0.0286 | 0.0225 | 0.0367 | 49.0% | 91.7% |
| Item-kNN | 0.0821 | 0.0254 | 0.0848 | 44.2% | 47.4% | 0.0741 | 0.0552 | 0.0862 | 59.2% | 40.9% |
| Matrix factorisation (ALS) | 0.0491 | 0.0177 | 0.0512 | 77.9% | 55.0% | 0.0434 | 0.0382 | 0.0528 | 88.9% | 50.2% |
| **Similar movies** (hybrid, app default) | 0.0644 | 0.0211 | 0.0674 | 49.8% | 74.8% | 0.0548 | 0.0435 | 0.0662 | 67.0% | 70.5% |
| Hybrid, unrestricted | 0.0971 | 0.0275 | 0.1011 | 29.9% | 32.2% | 0.0846 | 0.0576 | 0.0986 | 39.7% | 28.3% |

Coverage is the share of rated movies that appear in at least one list. Genre match is the mean
Jaccard overlap between the genres of the seed title and of each recommendation. The correlation
baseline's best validation setting only recommends movies with many ratings, hence its very low
coverage on latest-small.

## Screenshots

![Recommendations for a misspelled title, each with its reasons](docs/screenshots/recommendations.jpg)

![The evaluation tab inside the app](docs/screenshots/evaluation.jpg)

## Run it

Needs Python 3.12 or newer.

```bash
git clone https://github.com/AryanJoshi00/Movie-Recommendation-Tool.git
cd Movie-Recommendation-Tool
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The first run downloads MovieLens latest-small (about 1 MB) into `data/`.

To reproduce the results:

```bash
python -m movierec.evaluate --dataset ml-latest-small
python -m movierec.evaluate --dataset ml-1m   # 1M ratings, takes considerably longer
```

This writes metrics, tables and every validation trial to `results/`.

To run the checks:

```bash
pip install -r requirements-dev.txt
ruff check . && pytest -q
```

Tests build a tiny dataset of their own, so they need no download.

## Layout

```
movierec/
  data.py          download and load MovieLens
  dataset.py       sparse matrices and the temporal split
  models/          popularity, correlation, item-kNN, ALS, content, hybrid
  metrics.py       precision, recall, NDCG, coverage, bootstrap intervals
  evaluate.py      tune on validation, report on test
  search.py        fuzzy title search
  recommender.py   what the app calls: recommendations with reasons
streamlit_app.py   the web app
tests/             unit tests and headless app tests
results/           measured results
```

## Data and licence

Ratings come from [MovieLens](https://grouplens.org/datasets/movielens/) by GroupLens, University
of Minnesota. The data is **not** included in this repository; it is downloaded from
grouplens.org when needed, under the
[terms that ship with each dataset](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html)
(research and non-commercial use; ml-1m may not be redistributed). GroupLens does not endorse
this project.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context.
> ACM Transactions on Interactive Intelligent Systems 5, 4: 19:1–19:19.
> <https://doi.org/10.1145/2827872>

## Limits

- Offline metrics only. Nothing here was tested with live users.
- A "miss" may be a film the person would have enjoyed but never rated.
- MovieLens latest-small stops in September 2018, so newer films are not in the app.
