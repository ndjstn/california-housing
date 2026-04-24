# Predicting California Housing Values: 1990 Census to 2025 Zillow

A four-phase regression sequence on the 20,640-row California Housing benchmark that reaches RMSE 0.4834 with a clustered gradient boosting model (KMeans k=3 on lat/lon, separate boosting regressor per cluster), then joins the 1990 block-group medians to the current Zillow Home Value Index across 36 California counties for a 35-year reality check.

[![Watch the walkthrough on YouTube](https://img.youtube.com/vi/oVCvzCFw9fA/maxresdefault.jpg)](https://youtu.be/oVCvzCFw9fA)

The modeling half is a controlled study in feature engineering and spatial segmentation. The comparison half is descriptive: how much has the world moved relative to the 1990 training distribution, and does the movement track the same geographic structure the modeling half surfaced.

## Key results

| Phase | Best model | RMSE | MAE | R² |
| --- | --- | ---: | ---: | ---: |
| 1. Baseline (raw 8 features) | Random Forest | 0.5118 | 0.3421 | 0.7999 |
| 2. Engineered (+5 features) | Random Forest | 0.4885 | 0.3180 | 0.8179 |
| 3. Engineered + coast | Gradient Boosting | 0.4898 | 0.3250 | 0.8169 |
| 4. Clustered (KMeans k=3, per-cluster GB) | **Clustered GB** | **0.4834** | 0.3179 | **0.8217** |

All metrics are test-set values on an 80/20 split at a fixed seed, reported in the scikit-learn loader's native hundred-thousand-dollar units. The clustered gradient boosting configuration is a 5.6 percent RMSE reduction over the Phase 1 baseline. Coast-only (Phase 3) does not improve on engineered-only, which is a useful negative result — the spatial signal the coastline variable carries is already available to tree-based models through latitude and longitude.

The 2025 Zillow comparison across 36 California counties shows coastal counties multiplied several times over while inland counties lagged, reshuffling relative ranks.

## What is in this repo

`src/` holds the preprocessing, modeling, and evaluation modules — `data_loader.py`, `preprocessing.py`, `models.py`, `evaluation.py`. `run_project.py` at the repo root is the end-to-end script that exercises every module and writes the numerical outputs and figures. `notebooks/` contains the modeling experiments notebook and the 1990-to-2025 Zillow comparison notebook. `figures/` holds the final images used in the write-up and the walkthrough video. `outputs/` holds the numerical artifacts: the model comparison table, the per-phase best-model summary, the residuals plot, the feature importance chart, and a JSON summary.

`REPORT.md` is the long-form written analysis covering the data, the four-phase methodology, the results per phase, the limitations, and the ethical frame around redeploying a 1990 model against 2025 prices.

## How to reproduce

The 1990 dataset ships with scikit-learn via `fetch_california_housing` and loads on demand with no external download step. The 2025 Zillow data is the county-level Home Value Index CSV published by Zillow Research at <https://www.zillow.com/research/data/>; download the most recent `County_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv` and save it at `data/zillow_county_zhvi.csv` relative to the repo root if you want to reproduce the comparison notebook.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_project.py
jupyter lab notebooks/02_zillow_comparison.ipynb
```

`run_project.py` writes figures under `figures/` and numerical outputs under `outputs/`. The notebooks can be re-run in order and will regenerate the same figures.

## Further reading

The dataset itself deserves its own treatment, since most of the interesting modeling decisions follow from understanding why the target is capped, why rows are block groups rather than houses, and why location is carrying most of the signal. I wrote a separate post about that: <https://ndjstn.github.io/posts/california-housing-prices-dataset/>. The companion video at <https://youtu.be/oVCvzCFw9fA> is a ten-minute walkthrough of the modeling project and the 1990-to-2025 comparison.

## License

MIT. See [LICENSE](LICENSE).
