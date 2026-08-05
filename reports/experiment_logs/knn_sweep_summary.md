# KNN Sweep Summary

## Best Precision@10

| name                                                                                | model   | mode       | metric   | norm   |   shrinkage |   k_neighbors |   precision@10 |   recall@10 |   hitrate@10 |   coverage |   n_users_danh_gia |
|:------------------------------------------------------------------------------------|:--------|:-----------|:---------|:-------|------------:|--------------:|---------------:|------------:|-------------:|-----------:|-------------------:|
| KNN(item_based, cosine, k=5, norm=none, shrinkage=20.0, transform=inverse_plus_one) | KNN     | item_based | cosine   | none   |          20 |             5 |      0.0461217 |   0.0829445 |     0.331861 |   0.666137 |               4074 |

## Best HitRate@10

| name                                                                                | model   | mode       | metric   | norm   |   shrinkage |   k_neighbors |   precision@10 |   recall@10 |   hitrate@10 |   coverage |   n_users_danh_gia |
|:------------------------------------------------------------------------------------|:--------|:-----------|:---------|:-------|------------:|--------------:|---------------:|------------:|-------------:|-----------:|-------------------:|
| KNN(item_based, cosine, k=5, norm=none, shrinkage=20.0, transform=inverse_plus_one) | KNN     | item_based | cosine   | none   |          20 |             5 |      0.0461217 |   0.0829445 |     0.331861 |   0.666137 |               4074 |

## Best Coverage

| name                                                                             | model   | mode       | metric   | norm   |   shrinkage |   k_neighbors |   precision@10 |   recall@10 |   hitrate@10 |   coverage |   n_users_danh_gia |
|:---------------------------------------------------------------------------------|:--------|:-----------|:---------|:-------|------------:|--------------:|---------------:|------------:|-------------:|-----------:|-------------------:|
| KNN(item_based, cosine, k=5, norm=l2, shrinkage=0.0, transform=inverse_plus_one) | KNN     | item_based | cosine   | l2     |           0 |             5 |      0.0301669 |    0.061252 |     0.238586 |   0.796502 |               4074 |

## Notes

- So sánh các cấu hình KNN item-based, cosine với các normalization và shrinkage khác nhau.
- KNN được đánh giá trên test set sau khi fit trên train. Popularity là baseline đối chứng.
