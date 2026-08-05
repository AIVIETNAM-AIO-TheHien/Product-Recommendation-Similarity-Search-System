# Product Recommendation System with KNN & Leakage-Safe Hyperparameter Optimization

A from-scratch **Product Recommendation System** developed for the **AIO Conquer 2026 – Module 02** project.

The project implements the main recommendation pipeline manually using NumPy, SciPy, Pandas, and scikit-learn utilities, including:

* User-based and Item-based KNN recommendation
* Cosine, Euclidean, and Manhattan similarity
* Similarity normalization and shrinkage
* Popularity and Random baselines
* Leakage-safe temporal cross-validation
* Hyperparameter optimization with Optuna
* Legacy grid-search comparison
* Ranking evaluation metrics
* Statistical model comparison
* User segmentation with K-Means
* Interactive Streamlit dashboard
* Reproducible experiment artifacts

The goal is not only to obtain good recommendation metrics, but also to build an **evaluation workflow that prevents temporal leakage and avoids overestimating model performance**.

---

## 1. Problem Overview

Given historical user-product interactions, the system recommends products that a user is likely to interact with in the future.

The main recommender is based on **K-Nearest Neighbors (KNN)**.

Two collaborative-filtering strategies are implemented:

### User-Based KNN

Find users with interaction patterns similar to the target user and recommend products preferred by those neighbors.

### Item-Based KNN

Find products similar to products the target user has already interacted with and recommend the most relevant candidates.

The implementation supports multiple similarity metrics, normalization strategies, neighborhood sizes, shrinkage values, and similarity transformations.

---

## 2. Dataset

The project uses the **Online Retail dataset** containing transactional records from a UK-based online retailer.

The preprocessing pipeline converts the transactional data into an implicit-feedback user-item interaction matrix.

After preprocessing, the dataset used in the main experiments contains approximately:

| Statistic    |   Value |
| ------------ | ------: |
| Users        |   4,074 |
| Items        |   3,145 |
| Interactions | 264,510 |

For the real dataset, an observed user-item interaction is treated as implicit positive feedback.

Repeated purchases between the same user and item are collapsed into a single interaction while preserving the earliest interaction timestamp.

---

## 3. Data Preprocessing

The preprocessing pipeline is implemented in:

```text
src/data/loader.py
```

The pipeline removes:

* Missing `CustomerID`
* Non-positive quantities
* Cancelled invoices
* Invalid or administrative stock codes
* Non-positive prices

The original columns are converted into the internal schema:

```text
CustomerID  -> user_id
StockCode   -> item_id
InvoiceDate -> timestamp
```

The processed dataset is stored as:

```text
data/processed/
├── user_item_matrix.npz
├── timestamps.npz
├── mappings.pkl
├── items.csv
└── README.md
```

The user-item interaction matrix is stored as a sparse CSR matrix.

---

## 4. System Architecture

```text
Raw Online Retail Data
          |
          v
   Data Cleaning
          |
          v
 User-Item Matrix
 + Timestamp Matrix
          |
          v
 Temporal Data Split
          |
          +----------------------+
          |                      |
          v                      v
   Baseline Models          KNN Recommender
 Random / Popularity        User / Item Based
                                 |
                                 v
                        Similarity Engine
                    Cosine / Euclidean /
                         Manhattan
                                 |
                                 v
                       Hyperparameter Search
                             Optuna
                                 |
                                 v
                     Leakage-Safe Temporal CV
                                 |
                                 v
                        Locked Final Test
                                 |
                                 v
                 Evaluation + Statistical Tests
                                 |
                                 v
                      Streamlit Dashboard
```

---

## 5. Similarity Engine

Similarity functions are implemented from scratch in:

```text
src/similarity/metrics.py
```

Supported metrics:

```text
cosine
euclidean
manhattan
```

Supported preprocessing strategies include:

```text
none
minmax
zscore
mean_center
l2
```

Distance metrics can be converted into similarity scores using:

```text
inverse_plus_one
exp_neg
negative
```

For example, the inverse-distance transformation is:

```text
similarity = 1 / (1 + distance)
```

The implementation is vectorized with NumPy where possible.

Manhattan distance uses chunked computation to reduce temporary memory usage.

---

## 6. KNN Recommender

The KNN implementation is located in:

```text
src/recommend/knn.py
```

The recommender supports:

```text
mode:
    user_based
    item_based

metric:
    cosine
    euclidean
    manhattan

k:
    number of neighbors

norm:
    normalization strategy

shrinkage:
    similarity regularization

similarity_transform:
    distance-to-similarity transformation
```

### Shrinkage

Similarity shrinkage reduces the influence of similarities calculated from very small interaction overlaps.

Conceptually:

```text
adjusted_similarity
=
similarity * overlap / (overlap + shrinkage)
```

A high similarity computed from only a small number of shared interactions therefore receives less confidence.

---

## 7. Cold-Start Handling

If the system cannot generate personalized KNN recommendations for a user, it falls back to the **Popularity Recommender**.

This ensures that the recommendation pipeline can still return candidates for users with insufficient interaction history.

However, cold-start evaluation should not be interpreted as personalized KNN performance because these predictions may come from the popularity fallback.

---

## 8. Baseline Models

Two baseline recommenders are implemented:

### Random Recommender

Produces random candidate recommendations.

It acts as a lower-bound sanity check.

### Popularity Recommender

Recommends globally popular products that the user has not previously interacted with.

This is an important baseline because recommendation systems should not be considered successful merely because they outperform random recommendations.

---

# 9. Leakage-Safe Temporal Evaluation

One of the main focuses of this project is preventing **temporal data leakage**.

A random train-validation-test split is inappropriate for this problem because future interactions could indirectly influence model selection.

Instead, interactions are ordered chronologically.

The dataset is divided into five global temporal blocks:

```text
B1 | B2 | B3 | B4 | B5
```

Interactions sharing the same timestamp are kept inside the same block to prevent transactions from the same basket from leaking across different dataset partitions.

---

## Expanding-Window Cross-Validation

Hyperparameter optimization uses three expanding-window folds:

```text
Fold 1
Train: B1
Validation: B2

Fold 2
Train: B1 + B2
Validation: B3

Fold 3
Train: B1 + B2 + B3
Validation: B4
```

The final block is reserved for final evaluation:

```text
B5 = Locked Test Set
```

Therefore:

```text
B1 ────────────────> B2
B1 + B2 ──────────> B3
B1 + B2 + B3 ─────> B4

Hyperparameter Selection
          |
          v
B1 + B2 + B3 + B4
          |
          v
         B5
     Final Test
```

This structure prevents the final test period from participating in hyperparameter selection.

The implementation is located in:

```text
src/evaluate/temporal_cv.py
```

---

# 10. Evaluation Metrics

The system reports ranking-oriented recommendation metrics.

### Precision@K

Measures the fraction of recommended products that are relevant.

### Recall@K

Measures the fraction of relevant products successfully retrieved by the recommender.

### HitRate@K

Measures the fraction of users for whom the system retrieves at least one relevant item.

### Coverage

Measures how much of the product catalog appears in generated recommendations.

A recommender with very high precision but extremely low catalog coverage may simply recommend the same popular items repeatedly.

---

# 11. Hyperparameter Optimization with Optuna

Hyperparameter optimization is implemented in:

```text
run_optuna_cv.py
```

The main real-data search space includes:

```text
mode:
    user_based
    item_based

metric:
    cosine
    euclidean

norm:
    none
    l2

k:
    5
    10
    20
    30
    50
    75
    100

shrinkage:
    0
    5
    10
    25
    50
    100

similarity_transform:
    inverse_plus_one
    exp_neg
```

Manhattan distance is supported by the recommender but is not included in the default Optuna search because its dense distance computation is significantly more expensive.

The primary optimization objective is:

```text
Mean Validation Precision@10
```

across the three temporal folds.

---

# 12. Main Optuna Experiment

The finalized experiment used:

```text
30 Optuna trials
3 temporal validation folds
1 locked final test block
```

Best trial:

```text
Trial:      16
Mode:       item_based
Metric:     euclidean
Norm:       none
k:          5
Shrinkage:  100
Transform:  inverse_plus_one
```

Mean temporal CV result:

```text
Precision@10 = 0.064953
```

---

# 13. Locked Test Results

The selected KNN configuration was retrained using all development blocks:

```text
B1 + B2 + B3 + B4
```

and evaluated once on:

```text
B5
```

Results:

| Model      | Precision@10 |   Recall@10 |  HitRate@10 |    Coverage |
| ---------- | -----------: | ----------: | ----------: | ----------: |
| Random     |      0.00842 |     0.00318 |     0.07804 |     0.99746 |
| Popularity |  **0.04186** |     0.01879 | **0.29406** |     0.02321 |
| KNN        |      0.03778 | **0.02345** |     0.25995 | **0.45437** |

The KNN model did **not** outperform Popularity on Precision@10.

Compared with Popularity, KNN produced approximately:

```text
Precision@10: -9.8%
Recall@10:    +24.8%
Coverage:     ~19.6x higher
```

This illustrates an important recommendation-system trade-off.

Popularity concentrates heavily on globally popular products and therefore performs well on Precision@10.

KNN sacrifices some precision while retrieving a broader and more diverse portion of the catalog.

---

# 14. Statistical Comparison

A paired statistical comparison between KNN and Popularity was also performed.

Results:

```text
p-value ≈ 0.0147
Cohen's d ≈ -0.056
```

The Precision@10 difference is statistically detectable, but the effect size is very small.

Therefore, statistical significance should not automatically be interpreted as a practically large difference.

---

# 15. Temporal Drift

The selected KNN model achieved the following Precision@10 across validation periods:

```text
Fold 1: 0.07886
Fold 2: 0.06349
Fold 3: 0.05251
```

Performance decreases as validation moves further into the future.

This suggests that user behavior and product interactions change over time.

It also demonstrates why chronological evaluation is important for recommendation systems.

---

# 16. 50-Trial CV-Only Experiment

A larger Optuna search with 50 trials was also performed.

Best configuration:

```text
Mode:       item_based
Metric:     cosine
Norm:       none
k:          5
Shrinkage:  100
```

Mean temporal CV:

```text
Precision@10 = 0.067456
```

This experiment was executed in **CV-only mode**.

Its purpose was to investigate whether additional hyperparameter exploration could improve validation performance without evaluating the final test block again.

Therefore:

> The 50-trial result should be interpreted as validation evidence, not as a new unbiased final-test result.

The final block had already been observed in the earlier finalized experiment.

A completely new unbiased model comparison would require another untouched future holdout period.

---

# 17. Legacy Grid Search vs Optuna

The project also compares Optuna with a manually designed legacy grid-search workflow.

Under a matched budget:

```text
20 scheduled candidate evaluations
3 validation folds per candidate
60 model fits
```

Results:

| Search Method   | Best CV P@10 |   Test P@10 | Test Recall@10 |  HitRate@10 | Coverage |
| --------------- | -----------: | ----------: | -------------: | ----------: | -------: |
| Legacy Grid     |      0.05439 |     0.03297 |        0.02172 |     0.23204 |  0.48871 |
| Optuna First 20 |  **0.06495** | **0.03778** |    **0.02345** | **0.25995** |  0.45437 |

Approximate search time:

```text
Legacy Grid: 2183 s
Optuna:       203 s
```

Optuna was approximately:

```text
10.7x faster
```

under this experimental setup.

However, this comparison should not be interpreted as a pure optimization-algorithm benchmark because the two workflows do not explore perfectly identical search spaces.

In particular, expensive Manhattan configurations contributed significantly to the runtime of the legacy grid search.

---

# 18. User Segmentation

The project also includes an exploratory K-Means implementation:

```text
src/analysis/segmentation.py
```

It includes:

* K-Means++
* Multiple initialization runs
* Inertia calculation
* Silhouette analysis
* User feature generation
* Cluster interpretation

Segmentation is mainly used for analysis and the interactive dashboard.

It is not part of the primary KNN benchmark.

---

# 19. Synthetic Data

The repository provides a fake-data generator:

```text
src/data/fake_data.py
```

The synthetic dataset contains structured user and item groups so that recommendation behavior can be tested without requiring the full real dataset.

Synthetic interactions use explicit ratings:

```text
1 - 5
```

and the evaluation pipeline generally considers:

```text
rating >= 4
```

as relevant.

This differs from the real Online Retail dataset, where observed purchases are treated as implicit positive feedback.

Fake-data experiments should therefore not be directly compared with real-data results.

---

# 20. Streamlit Dashboard

The interactive dashboard is implemented in:

```text
streamlit_app.py
```

The application contains four major sections:

```text
Overview
Optuna 30
Evaluation
Live Lab
```

The dashboard reads committed experiment artifacts rather than silently rerunning expensive Optuna experiments.

Artifact validation is implemented in:

```text
src/demo/dashboard_data.py
```

It checks:

* Required files
* Expected columns
* Numeric validity
* Trial consistency
* Fold consistency
* Best-trial consistency
* Dataset metadata
* Locked-test status

---

## ⚠️ Important: Streamlit / Starlette Compatibility

The dashboard currently relies on the following **known working dependency combination**:

```text
streamlit==1.60.0
starlette==1.3.1
```

These versions are intentionally pinned in:

```text
requirements.txt
```

### Do not automatically upgrade Streamlit or Starlette

During development, the following combination caused runtime failures:

```text
streamlit==1.61.0
starlette==1.4.0
```

Even though:

```bash
python -m pip check
```

reported:

```text
No broken requirements found.
```

the Streamlit server could still fail with an HTTP 500 error similar to:

```text
TypeError: GZipResponder.__init__() missing 1 required keyword-only argument:
'thread_minimum_size'
```

The error originates from the Streamlit / Starlette GZip middleware compatibility layer rather than from the recommendation-system code.

Therefore:

> A successful `pip check` does not necessarily guarantee runtime API compatibility between installed libraries.

If the dashboard fails after cloning the repository, verify the installed versions first.

```bash
python -c "import streamlit, starlette; print('streamlit:', streamlit.__version__); print('starlette:', starlette.__version__)"
```

Expected output:

```text
streamlit: 1.60.0
starlette: 1.3.1
```

If different versions are installed, restore the tested versions:

```bash
python -m pip install --force-reinstall "streamlit==1.60.0" "starlette==1.3.1"
```

---

# 21. Project Structure

```text
recsys-baitap/
│
├── data/
│   ├── raw/
│   │   └── Online Retail.xlsx
│   │
│   └── processed/
│       ├── user_item_matrix.npz
│       ├── timestamps.npz
│       ├── mappings.pkl
│       ├── items.csv
│       └── README.md
│
├── docs/
│   ├── CAU_TRUC_THU_MUC.md
│   ├── KICH_BAN_VIDEO_TOI_UU.md
│   ├── KICH_BAN_DEMO_TOI_UU.md
│   └── knn_giaithich.html
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_similarity_analysis.ipynb
│   └── 03_demo_fake.ipynb
│
├── reports/
│   ├── optuna_real/
│   ├── optuna_50_cv/
│   ├── grid_vs_optuna_real/
│   ├── experiment_logs/
│   ├── BAO_CAO_CHINH.md
│   ├── bang_ket_qua.md
│   ├── ket_qua_validation.csv
│   └── ket_qua_thi_nghiem.csv
│
├── scripts/
│
├── src/
│   ├── analysis/
│   │   └── segmentation.py
│   │
│   ├── data/
│   │   ├── fake_data.py
│   │   └── loader.py
│   │
│   ├── demo/
│   │   └── dashboard_data.py
│   │
│   ├── evaluate/
│   │   ├── metrics.py
│   │   └── temporal_cv.py
│   │
│   ├── recommend/
│   │   └── knn.py
│   │
│   └── similarity/
│       └── metrics.py
│
├── tests/
│
├── .streamlit/
│   └── config.toml
│
├── run_experiments.py
├── run_optuna_cv.py
├── run_legacy_grid_cv.py
├── streamlit_app.py
├── requirements.txt
└── README.md
```

---

# 22. Installation

## Clone the repository

```bash
git clone https://github.com/AIVIETNAM-AIO-tuankietdzvl1/recsys-baitap.git

cd recsys-baitap
```

---

## Create a virtual environment

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### Linux / macOS

```bash
python -m venv .venv
source .venv/bin/activate
```

---

## Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify the environment:

```bash
python -m pip check
```

Then verify the Streamlit compatibility versions:

```bash
python -c "import streamlit, starlette; print('streamlit:', streamlit.__version__); print('starlette:', starlette.__version__)"
```

Expected:

```text
streamlit: 1.60.0
starlette: 1.3.1
```

---

# 23. Run the Streamlit Demo

Start the dashboard with:

```bash
python -m streamlit run streamlit_app.py
```

Using:

```bash
python -m streamlit
```

instead of the standalone:

```bash
streamlit
```

command is recommended because it ensures Streamlit is executed from the same Python environment in which the project dependencies were installed.

The dashboard normally becomes available at:

```text
http://localhost:8501
```

---

## Windows UTF-8

If Vietnamese characters or terminal output are displayed incorrectly on Windows PowerShell:

```powershell
$env:PYTHONUTF8 = 1
python -m streamlit run streamlit_app.py
```

---

# 24. Run Tests

Run the full test suite:

```bash
python -m pytest
```

For more detailed output:

```bash
python -m pytest -v
```

---

# 25. Run the Basic Experiment Pipeline

The basic experiment workflow can be executed using:

```bash
python run_experiments.py
```

This pipeline performs:

```text
Training
   |
Validation
   |
Model Selection
   |
Train + Validation
   |
Final Test
```

It can operate using either processed real data or the synthetic dataset.

---

# 26. Run Optuna Temporal CV

Run the default real-data experiment:

```bash
python run_optuna_cv.py
```

Specify the number of trials:

```bash
python run_optuna_cv.py --n-trials 30
```

---

## CV-Only Mode

To perform hyperparameter exploration without opening the final test block:

```bash
python run_optuna_cv.py --n-trials 50 --tune-only
```

This is the recommended mode when continuing hyperparameter experimentation after a final test has already been evaluated.

---

## Resume an Optuna Study

The experiment runner supports persistent Optuna studies.

Use:

```bash
python run_optuna_cv.py --resume
```

when continuing an existing study.

---

# 27. Run Legacy Grid Search

The legacy search workflow can be executed using:

```bash
python run_legacy_grid_cv.py
```

This script is mainly intended for comparison with the Optuna-based optimization pipeline.

---

# 28. Reproducibility

Important experiments use fixed random seeds where appropriate.

Experiment artifacts are saved under:

```text
reports/
```

including:

* Trial results
* Hyperparameters
* Validation metrics
* Test metrics
* Statistical comparisons
* Markdown reports
* CSV files
* Optuna study information

The Streamlit dashboard reads these stored artifacts so results shown in the UI correspond to actual recorded experiments.

---

# 29. Experimental Boundaries

The reported results should be interpreted within the scope of this repository.

They represent:

```text
Offline historical evaluation
on the processed Online Retail dataset
```

They do not represent:

* Online A/B testing
* Production recommendation performance
* Real-time user behavior
* Other product domains
* Other populations

In particular, the final test block from the finalized 30-trial experiment has already been observed.

Future model development should avoid repeatedly optimizing against this same test period.

A new unbiased comparison would require an additional untouched future holdout.

---

# 30. Current Limitations

### Dense Similarity Matrices

The current KNN implementation converts data to dense arrays when constructing similarity matrices.

This makes the implementation suitable for educational and moderate-scale experiments but not for large production catalogs.

Memory and computation can grow approximately quadratically with the number of users or items.

---

### Binary Interaction Representation

Real transactions are collapsed into binary user-item interactions.

Therefore, information such as:

* Purchase frequency
* Quantity
* Monetary value
* Recency strength

is not fully exploited by the current recommender.

---

### Offline Evaluation Only

The current system evaluates recommendations using historical offline data.

Actual recommendation quality would eventually require online experimentation.

---

### Temporal Drift

Validation performance decreases over later temporal folds.

This indicates that a static recommender may become less effective as user preferences and product distributions evolve.

---

# 31. Future Improvements

Potential extensions include:

* Sparse nearest-neighbor computation
* Approximate Nearest Neighbor search
* FAISS-based retrieval
* Implicit-feedback weighting
* BM25 interaction weighting
* Purchase-frequency features
* Recency-aware recommendation
* Matrix factorization
* Bayesian Personalized Ranking
* LightFM
* Neural collaborative filtering
* Hybrid content + collaborative recommendation
* Diversity-aware reranking
* Novelty metrics
* NDCG@K
* MAP@K
* MRR
* Additional untouched temporal holdouts

---

# 32. Key Takeaway

A more complex recommender does not automatically outperform a simple baseline on every metric.

In the locked final test:

```text
Popularity
    -> higher Precision@10

KNN
    -> higher Recall@10
    -> dramatically higher catalog coverage
```

The main lesson of this project is therefore not simply:

```text
"KNN is better."
```

Instead:

```text
Recommendation quality is multidimensional.
```

Model selection must consider:

* Precision
* Recall
* Hit rate
* Catalog coverage
* Temporal robustness
* Statistical evidence
* Evaluation leakage
* Computational cost

A trustworthy evaluation procedure is just as important as the recommendation algorithm itself.
