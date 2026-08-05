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
- Complete trials: 30
- Best trial: 16
- Mean CV Precision@10: 0.06495322
- Best parameters: `{'mode': 'item_based', 'metric': 'euclidean', 'norm': 'none', 'k': 5, 'shrinkage': 100.0}`
- Search excludes Manhattan by default because its current dense implementation is much more expensive; pass it explicitly via `--metrics` to include it.
- Only `none` and `l2` normalization are searched because the dataset is implicit binary feedback; mean-centering would turn every observed value into zero.

## Best trial by fold

| fold | precision | recall | hitrate | coverage | n_users | seconds |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.078864 | 0.0381851 | 0.474604 | 0.324642 | 1831 | 2.56937 |
| 2 | 0.0634904 | 0.0328128 | 0.400311 | 0.397456 | 1931 | 4.23438 |
| 3 | 0.0525052 | 0.0271241 | 0.347599 | 0.413672 | 1916 | 4.01224 |

This file contains validation evidence only. The locked test is reported separately after finalization.
