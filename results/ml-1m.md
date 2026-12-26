# Test results: ml-1m

## user_history

| Model | precision@10 | recall@10 | NDCG@10 | coverage@10 |
|---|---:|---:|---:|---:|
| Popularity (baseline) | 0.0793 | 0.0478 | 0.0903 | 3.2% |
| Pearson correlation (original idea) | 0.0326 | 0.0204 | 0.0363 | 25.8% |
| Content (genres, tags, year) | 0.0309 | 0.0277 | 0.0386 | 40.0% |
| Item-kNN | 0.1010 | 0.0810 | 0.1235 | 14.5% |
| Matrix factorisation (ALS) | 0.1031 | 0.0880 | 0.1270 | 20.4% |
| **Similar movies** (hybrid, app default) | 0.0850 | 0.0776 | 0.1070 | 27.8% |
| Hybrid, unrestricted | 0.1093 | 0.0907 | 0.1339 | 16.0% |

## single_title

| Model | precision@4 | recall@4 | NDCG@4 | coverage@4 | genre match@4 | precision@10 | recall@10 | NDCG@10 | coverage@10 | genre match@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity (baseline) | 0.0904 | 0.0224 | 0.0944 | 2.1% | 14.9% | 0.0793 | 0.0478 | 0.0903 | 3.2% | 14.1% |
| Pearson correlation (original idea) | 0.0163 | 0.0044 | 0.0173 | 31.6% | 23.6% | 0.0158 | 0.0100 | 0.0178 | 32.0% | 22.6% |
| Content (genres, tags, year) | 0.0373 | 0.0114 | 0.0406 | 36.5% | 94.8% | 0.0286 | 0.0225 | 0.0367 | 49.0% | 91.7% |
| Item-kNN | 0.0821 | 0.0254 | 0.0848 | 44.2% | 47.4% | 0.0741 | 0.0552 | 0.0862 | 59.2% | 40.9% |
| Matrix factorisation (ALS) | 0.0491 | 0.0177 | 0.0512 | 77.9% | 55.0% | 0.0434 | 0.0382 | 0.0528 | 88.9% | 50.2% |
| **Similar movies** (hybrid, app default) | 0.0644 | 0.0211 | 0.0674 | 49.8% | 74.8% | 0.0548 | 0.0435 | 0.0662 | 67.0% | 70.5% |
| Hybrid, unrestricted | 0.0971 | 0.0275 | 0.1011 | 29.9% | 32.2% | 0.0846 | 0.0576 | 0.0986 | 39.7% | 28.3% |
