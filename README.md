# AIO Conquer 2026 · KNN Product Recommendation

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](requirements.txt)
[![Optuna](https://img.shields.io/badge/Optuna-B45309)](run_optuna_cv.py)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)](streamlit_app.py)

This Module 02 project compares user-based and item-based KNN recommenders on the Online Retail dataset. It uses Optuna and chronological validation folds to keep future transactions out of model selection.

[Read the report](reports/optuna_real/report.md) · [View test results](reports/optuna_real/test_results.csv) · [Quick start](#quick-start)

## Results

Offline results on the final time block (B5), held out from hyperparameter tuning:

| Model | Precision@10 | Recall@10 | HitRate@10 | Coverage |
| --- | ---: | ---: | ---: | ---: |
| Random | 0.00842 | 0.00318 | 0.07804 | 0.99746 |
| Popularity | **0.04186** | 0.01879 | **0.29406** | 0.02321 |
| KNN | 0.03778 | **0.02345** | 0.25995 | 0.45437 |

Compared with Popularity, KNN retrieves more relevant items and covers a larger share of the catalog, at the cost of lower Precision@10. Random covers the most products but has the weakest ranking scores. This is an offline comparison, not an A/B test.

## Quick start

```bash
git clone https://github.com/AIVIETNAM-AIO-TheHien/Product-Recommendation-Similarity-Search-System.git
cd Product-Recommendation-Similarity-Search-System
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS and Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

The dashboard reads saved experiment results without rerunning Optuna. Keep the Streamlit and Starlette versions pinned in `requirements.txt` to avoid compatibility issues.

## Data and evaluation

- **Data:** Convert Online Retail transactions into implicit user–item interactions, keeping the earliest timestamp for each repeated pair.
- **Models:** User- and item-based KNN support several similarity metrics and shrinkage. Popularity serves as both a baseline and a fallback when a user has insufficient history.
- **Validation:** Use expanding training windows across B1–B4 and reserve B5 for final evaluation. To tune after the held-out results have been seen, use `python run_optuna_cv.py --n-trials 50 --tune-only`.

## Repository structure

| Path | Contents |
| --- | --- |
| [`src/`](src/) | Preprocessing, similarity, KNN, temporal cross-validation, and user segmentation |
| [`run_optuna_cv.py`](run_optuna_cv.py) | Hyperparameter tuning with Optuna |
| [`reports/`](reports/) | Metrics, parameters, validation results, and error analysis |
| [`streamlit_app.py`](streamlit_app.py) | Experiment dashboard |
| [`tests/`](tests/) | Pipeline tests |

[Original team repository](https://github.com/AIVIETNAM-AIO-tuankietdzvl1/recsys-baitap) · [Archived detailed README](https://github.com/AIVIETNAM-AIO-TheHien/Product-Recommendation-Similarity-Search-System/blob/88fde9045928a5ef4aa2e056056d740212031275/README.md)
