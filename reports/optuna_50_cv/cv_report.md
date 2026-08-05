# Optuna temporal-CV tuning report

Real processed data: 4,074 users x 3,145 items, 264,510 interactions.

Five global chronological blocks were balanced by interaction count while keeping equal timestamps in one block. Model selection used B1->B2, B1+B2->B3, and B1+B2+B3->B4. B5 remained locked.

## Temporal blocks

| block | interactions | users | start | end | n_users_warm | n_users_cold |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | 52906 | 1513 | 2010-12-01 08:26:00 | 2011-02-23 10:58:00 | 0 | 1513 |
| B2 | 52905 | 1831 | 2011-02-23 11:11:00 | 2011-05-19 13:57:00 | 850 | 981 |
| B3 | 52924 | 1931 | 2011-05-19 13:58:00 | 2011-08-25 09:55:00 | 1321 | 610 |
| B4 | 52880 | 1916 | 2011-08-25 10:00:00 | 2011-10-24 15:05:00 | 1345 | 571 |
| B5 | 52895 | 1935 | 2011-10-24 15:19:00 | 2011-12-09 12:50:00 | 1536 | 399 |

## Search

- Seed: 42
- Complete trials: 50
- Best trial: 11
- Mean CV Precision@10: 0.06745621
- Best parameters: `{'mode': 'item_based', 'metric': 'cosine', 'norm': 'none', 'k': 5, 'shrinkage': 100.0, 'similarity_transform': 'inverse_plus_one'}`
- Search excludes Manhattan by default because its current dense implementation is much more expensive; pass it explicitly via `--metrics` to include it.
- Only `none` and `l2` normalization are searched because the dataset is implicit binary feedback; mean-centering would turn every observed value into zero.
- Euclidean and Manhattan search the configured `similarity_transform` values. Cosine is already a similarity, so its effective transform is fixed to `inverse_plus_one` and does not consume a redundant Optuna parameter.

## Best trial by fold

| fold | precision | recall | hitrate | coverage | n_users | seconds |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.0805025 | 0.0396282 | 0.484981 | 0.304293 | 1831 | 2.79719 |
| 2 | 0.0669601 | 0.0364885 | 0.421025 | 0.361208 | 1931 | 3.63794 |
| 3 | 0.0549061 | 0.0287556 | 0.36691 | 0.365024 | 1916 | 3.99874 |

This file contains validation evidence only. The locked test is reported separately after finalization.
