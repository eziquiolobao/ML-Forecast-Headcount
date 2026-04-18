# Headcount Forecasting with Machine Learning

Predicting firm-wide headcount for March 2026 using historical monthly data and a multi-model comparison approach.

## Objective

Build and evaluate four forecasting models on ~9 years of monthly headcount data, select the best performer via walk-forward validation, and generate a point estimate with a 95% confidence interval.

## Models

| Model | Approach | Test MAPE |
|-------|----------|-----------|
| **Prophet** | Additive decomposition with yearly seasonality | **1.63%** |
| Ridge Regression | Linear model with L2 regularization on engineered features (α tuned via TimeSeriesSplit) | 1.70% |
| SARIMA | Classical seasonal ARIMA via auto-selection | 1.72% |
| XGBoost | Gradient-boosted trees on engineered features (hyperparameters tuned via TimeSeriesSplit) | 1.82% |

**Best model: Prophet** with a test MAPE of 1.63% on the held-out 6-month window. All four models cluster within ~0.2 pp, which is the expected behavior for a univariate monthly series with ~96 training rows.

> **Note:** An earlier version of this notebook reported Ridge at 0.61% MAPE. That result was an artifact of look-ahead leakage in the feature engineering — several features (`ma_*`, `ewma_mom`, `yoy_change`, `rolling_std_6m`, `acceleration`, `detrended`) included the current month's observation while predicting that same month's change, and the polynomial trend for `detrended` was fit on the full series (including the test window). Both issues are now fixed. See `Headcount_Forecast_Report.md` §4a for details.

## Feature Engineering

16 features organized in three tiers. Every feature on row `t` uses data only through `t-1` (enforced via `.shift(1)`), so the target `mom_change[t]` cannot leak into its own predictors.

- **Tier 1 (Essential):** Lagged MoM changes (1, 3, 5, 12), past-only rolling means (3, 6, 12-month), cyclical month encoding (sin/cos), polynomial trend
- **Tier 2 (Recommended):** Past-only rolling volatility, YoY change (Hc[t-1] − Hc[t-13]), EWMA momentum, detrended previous headcount
- **Tier 3 (Optional):** Acceleration of past MoM changes

## Methodology

1. **EDA** — STL decomposition, ACF/PACF analysis, seasonal heatmaps, YoY growth trends
2. **Data prep** — Structural break detection and exclusion (pre-Feb 2017 data removed)
3. **Hyperparameter tuning** — XGBoost (n_estimators × max_depth × learning_rate) and Ridge (α) tuned via 5-fold `TimeSeriesSplit` on the training set only. The `detrended` feature's trend line is refit inside each fold to avoid leaking future trend information.
4. **Validation** — Walk-forward one-step-ahead forecasting on a 6-month holdout (Sep 2025 -- Feb 2026)
5. **Final forecast** — All models retrained on full dataset; ensemble average included alongside individual predictions

## Project Structure

```
.
├── headcount_forecast.ipynb   # Full analysis notebook (EDA, modeling, evaluation)
├── Headcount Data.csv         # Monthly headcount data
├── Headcount_Forecast_Report.md  # Written summary report
└── README.md
```

## Key Results

- **March 2026 forecast (Prophet):** 34,609 (95% CI: 34,112 -- 35,162)
- **Ensemble forecast:** 35,132 (95% CI: 34,223 -- 36,056)
- Current headcount (Feb 2026): 35,425 — all four models project a flat-to-slight-decline March (−816 to +77)
- No model dominates once leakage is removed: Prophet, Ridge, SARIMA, and XGBoost all fall within a 0.2 pp MAPE band

## Tech Stack

- **Python** (pandas, NumPy, scikit-learn, XGBoost, statsmodels, Prophet, pmdarima)
- **Visualization:** matplotlib, seaborn

## How to Run

```bash
pip install pandas numpy scikit-learn xgboost statsmodels prophet pmdarima matplotlib seaborn
jupyter notebook headcount_forecast.ipynb
```
