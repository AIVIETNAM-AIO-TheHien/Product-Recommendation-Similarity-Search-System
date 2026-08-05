# Legacy grid versus Optuna on real temporal folds

Data: 4,074 users x 3,145 items, 264,510 interactions.

## Comparison contract

- Both methods use the exact same timestamp-group blocks and three expanding folds: B1->B2, B1+B2->B3, B1+B2+B3->B4.
- Equal scheduled budget is 20 candidate evaluations = 60 CV fits per method. The legacy schedule contains only 18 unique configurations because one entry is repeated three times.
- The legacy schedule is taken unchanged from `bang_cau_hinh(False)`, including Manhattan and normalization choices that are inefficient or weak for implicit binary data.
- Optuna's trial-16 winner was already found inside its first 20 trials; trials 21-30 did not improve the best score.
- B5 had already been opened by the earlier Optuna run. This is therefore a prespecified retrospective benchmark, not a new unbiased holdout.

## Budget-matched result

| method | scheduled_evaluations | unique_configurations | cv_fits | best_cv_precision | test_precision | test_recall | test_hitrate | test_coverage | search_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| legacy_grid_20 | 20 | 18 | 60 | 0.0543899 | 0.0329716 | 0.0217202 | 0.232041 | 0.488712 | 2183.33 |
| optuna_first_20 | 20 | 19 | 60 | 0.0649532 | 0.0377778 | 0.0234512 | 0.259948 | 0.454372 | 203.35 |
| optuna_all_30 | 30 | 22 | 90 | 0.0649532 | 0.0377778 | 0.0234512 | 0.259948 | 0.454372 | 314.556 |

- Legacy grid winner: `{'mode': 'item_based', 'metric': 'cosine', 'norm': 'none', 'k': 5}`
- Optuna winner: `{'mode': 'item_based', 'metric': 'euclidean', 'norm': 'none', 'k': 5, 'shrinkage': 100.0}`
- Optuna best CV Precision@10 relative to legacy grid: +19.4%.
- Optuna test Precision@10 relative to legacy grid: +14.6%.
- Optuna test Recall@10: +8.0%; HitRate@10: +12.0%; coverage: -7.0% versus legacy grid.
- Under the 20-evaluation budget, Optuna search was 10.7x faster because the legacy schedule spent most of its time recomputing dense Manhattan distances.
- Popularity still has the highest test Precision@10 (0.041860); Optuna improves the old KNN but does not beat this baseline.

## Test models

| selection_method | config | precision@10 | recall@10 | hitrate@10 | coverage | n_users_danh_gia | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random | {} | 0.00842377 | 0.00318372 | 0.0780362 | 0.997456 | 1935 | 0.994068 |
| popularity | {} | 0.0418605 | 0.0187917 | 0.294057 | 0.0232114 | 1935 | 0.185468 |
| legacy_grid | {"k": 5, "metric": "cosine", "mode": "item_based", "norm": "none"} | 0.0329716 | 0.0217202 | 0.232041 | 0.488712 | 1935 | 3.97113 |
| optuna | {"k": 5, "metric": "euclidean", "mode": "item_based", "norm": "none", "shrinkage": 100.0} | 0.0377778 | 0.0234512 | 0.259948 | 0.454372 | 1935 | 4.49475 |

## Statistical comparison

Legacy grid KNN thấp hơn Optuna KNN trung bình 0.0048; khác biệt có ý nghĩa thống kê (p=6.915e-07, d=-0.113).

## Top five legacy-grid entries by CV Precision

| schedule_index | experiment_group | mode | metric | norm | k | mean_precision | mean_recall | mean_hitrate | mean_coverage | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | 2_quet_k | item_based | cosine | none | 5 | 0.0543899 | 0.0277736 | 0.339481 | 0.402544 | 9.0106 |
| 13 | 2_quet_k | item_based | cosine | none | 10 | 0.0504571 | 0.0243568 | 0.313785 | 0.399788 | 7.34352 |
| 6 | 1_metric_x_scaling | item_based | euclidean | zscore | 20 | 0.0504001 | 0.0211488 | 0.30782 | 0.179968 | 11.9512 |
| 0 | 1_metric_x_scaling | item_based | cosine | none | 20 | 0.0481705 | 0.022017 | 0.301209 | 0.426921 | 9.85296 |
| 19 | 3_user_vs_item | item_based | cosine | none | 20 | 0.0481705 | 0.022017 | 0.301209 | 0.426921 | 9.03476 |

## Interpretation

This comparison answers whether the new Optuna search procedure beats the repository's old staged schedule under the same temporal protocol and scheduled evaluation budget. It does not isolate the search algorithm alone, because the two procedures also search different hyperparameter spaces.
