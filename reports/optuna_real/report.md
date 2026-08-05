# Real-data Optuna KNN evaluation

Data: 4,074 users x 3,145 items, 264,510 interactions.

## Leakage controls

- Equal timestamps are never split across blocks, preventing same-basket items from appearing on both sides of a boundary.
- Optuna used only B1-B4 through three expanding temporal folds; B5 was opened once after the best parameters were fixed.
- Cold-start users were not backfilled with future interactions.

## Temporal blocks

| block | interactions | users | start | end | n_users_warm | n_users_cold |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 52906 | 1513 | 2010-12-01 08:26:00 | 2011-02-23 10:58:00 | 0 | 1513 |
| B2 | 52905 | 1831 | 2011-02-23 11:11:00 | 2011-05-19 13:57:00 | 850 | 981 |
| B3 | 52924 | 1931 | 2011-05-19 13:58:00 | 2011-08-25 09:55:00 | 1321 | 610 |
| B4 | 52880 | 1916 | 2011-08-25 10:00:00 | 2011-10-24 15:05:00 | 1345 | 571 |
| B5 | 52895 | 1935 | 2011-10-24 15:19:00 | 2011-12-09 12:50:00 | 1536 | 399 |

## Selected model

- Best trial: 16
- Search budget: 30 trials (22 unique configurations)
- Mean CV Precision@10: 0.06495322
- Parameters: `{'mode': 'item_based', 'metric': 'euclidean', 'norm': 'none', 'k': 5, 'shrinkage': 100.0}`

## Best-trial CV stability

| fold | precision | recall | hitrate | coverage | n_users |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.078864 | 0.0381848 | 0.474604 | 0.324642 | 1831 |
| 2 | 0.0634904 | 0.0328127 | 0.400311 | 0.397456 | 1931 |
| 3 | 0.0525052 | 0.0271243 | 0.347599 | 0.413672 | 1916 |

Precision@10 decreases across the successive validation windows, which is evidence of temporal drift rather than a stable validation level.

## Locked-test results

| recommender | precision@10 | recall@10 | hitrate@10 | coverage | n_users_danh_gia | seconds |
| --- | --- | --- | --- | --- | --- | --- |
| Random (sàn) | 0.00842377 | 0.00318372 | 0.0780362 | 0.997456 | 1935 | 1.13343 |
| Popularity (baseline) | 0.0418605 | 0.0187917 | 0.294057 | 0.0232114 | 1935 | 0.180857 |
| KNN(item_based, euclidean, k=5, norm=none) | 0.0377778 | 0.0234512 | 0.259948 | 0.454372 | 1935 | 5.42656 |

Against Popularity, the selected KNN has 9.8% lower Precision@10 and 24.8% higher Recall@10; its catalog coverage is 19.6x as large.

## Selected KNN by test-user segment

| segment | precision@10 | recall@10 | hitrate@10 | coverage | n_users_danh_gia |
| --- | --- | --- | --- | --- | --- |
| overall | 0.0377778 | 0.0234512 | 0.259948 | 0.454372 | 1935 |
| warm | 0.0300781 | 0.0233731 | 0.213542 | 0.454372 | 1536 |
| cold | 0.0674185 | 0.0237515 | 0.438596 | 0.00317965 | 399 |

The cold-start row uses KNN's built-in Popularity fallback, so it does not measure personalized neighbor quality.

## KNN versus Popularity

KNN(item_based, euclidean, k=5, norm=none) thấp hơn Popularity (baseline) trung bình 0.0041; khác biệt có ý nghĩa thống kê (p=0.01468, d=-0.056).

95% CI for per-user Precision@10 difference: (-0.007361150521810553, -0.0008042241551920299).

## Interpretation boundary

These results validate this processed Online Retail snapshot and the stated temporal protocol. They are not evidence from an online A/B test or a different production population.
