# Evaluation results

2000 held-out users, 5 liked anime shown as seeds, everything else they liked is the answer key, K = 10. Coverage = share of the 17562 catalog anime that was recommended to at least one test user. Diversity = average genre difference inside a list. Novelty = average -log2(popularity share), higher means less mainstream.

| Method | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | HitRate@10 | Coverage | Diversity | Novelty | Latency ms |
|---|---|---|---|---|---|---|---|---|---|
| Random | 0.021 | 0.002 | 0.021 | 0.007 | 0.178 | 0.351 | 0.890 | 14.551 | 0.05 |
| Most popular | 0.455 | 0.051 | 0.480 | 0.340 | 0.955 | 0.001 | 0.838 | 8.168 | 0.08 |
| Story only (alpha=0) | 0.118 | 0.014 | 0.135 | 0.061 | 0.626 | 0.121 | 0.790 | 14.106 | 0.59 |
| Fans only (alpha=1) | 0.582 | 0.075 | 0.615 | 0.476 | 0.991 | 0.094 | 0.736 | 9.525 | 0.56 |
| Hybrid alpha=0.3 | 0.550 | 0.071 | 0.586 | 0.440 | 0.987 | 0.106 | 0.717 | 9.912 | 0.56 |
| Hybrid alpha=0.5 | 0.573 | 0.074 | 0.608 | 0.466 | 0.989 | 0.100 | 0.726 | 9.693 | 0.56 |
| Hybrid alpha=0.7 | 0.580 | 0.075 | 0.614 | 0.473 | 0.990 | 0.097 | 0.731 | 9.601 | 0.55 |
| Hybrid alpha=0.85 | 0.582 | 0.075 | 0.616 | 0.475 | 0.991 | 0.095 | 0.733 | 9.559 | 0.56 |
| 0.7 + one per show (gems 0) | 0.526 | 0.065 | 0.556 | 0.410 | 0.977 | 0.066 | 0.777 | 9.305 | 0.89 |
| 0.7 + one per show + gems 0.2 (APP DEFAULT) | 0.523 | 0.064 | 0.554 | 0.408 | 0.977 | 0.070 | 0.775 | 9.362 | 0.89 |
| 0.7 + one per show + gems 0.5 | 0.517 | 0.064 | 0.548 | 0.402 | 0.976 | 0.078 | 0.773 | 9.477 | 0.89 |
| 0.7 + one per show + gems 1.0 | 0.496 | 0.062 | 0.529 | 0.384 | 0.970 | 0.092 | 0.771 | 9.939 | 0.89 |
