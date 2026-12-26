# Test results: ml-latest-small

## user_history

| Model | precision@10 | recall@10 | NDCG@10 | coverage@10 |
|---|---:|---:|---:|---:|
| Popularity (baseline) | 0.0553 | 0.0490 | 0.0729 | 1.2% |
| Pearson correlation (original idea) | 0.0632 | 0.0505 | 0.0802 | 4.2% |
| Content (genres, tags, year) | 0.0173 | 0.0226 | 0.0251 | 15.5% |
| Item-kNN | 0.0837 | 0.0821 | 0.1057 | 6.2% |
| Matrix factorisation (ALS) | 0.0859 | 0.0891 | 0.1130 | 6.4% |
| **Similar movies** (hybrid, app default) | 0.0837 | 0.0906 | 0.1117 | 8.7% |
| Hybrid, unrestricted | 0.0924 | 0.0955 | 0.1195 | 7.2% |

## single_title

| Model | precision@4 | recall@4 | NDCG@4 | coverage@4 | genre match@4 | precision@10 | recall@10 | NDCG@10 | coverage@10 | genre match@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Popularity (baseline) | 0.0707 | 0.0245 | 0.0779 | 0.6% | 17.5% | 0.0555 | 0.0491 | 0.0731 | 1.2% | 16.3% |
| Pearson correlation (original idea) | 0.0393 | 0.0168 | 0.0417 | 0.1% | 15.7% | 0.0210 | 0.0245 | 0.0331 | 0.1% | 14.7% |
| Content (genres, tags, year) | 0.0155 | 0.0046 | 0.0174 | 19.4% | 77.9% | 0.0154 | 0.0133 | 0.0187 | 34.0% | 80.1% |
| Item-kNN | 0.0558 | 0.0222 | 0.0587 | 16.5% | 29.6% | 0.0493 | 0.0502 | 0.0627 | 27.2% | 26.7% |
| Matrix factorisation (ALS) | 0.0464 | 0.0228 | 0.0514 | 22.8% | 30.3% | 0.0404 | 0.0480 | 0.0556 | 35.9% | 27.8% |
| **Similar movies** (hybrid, app default) | 0.0498 | 0.0205 | 0.0533 | 19.5% | 56.7% | 0.0425 | 0.0452 | 0.0556 | 33.8% | 54.0% |
| Hybrid, unrestricted | 0.0802 | 0.0299 | 0.0870 | 1.6% | 18.6% | 0.0662 | 0.0655 | 0.0867 | 4.8% | 18.2% |
