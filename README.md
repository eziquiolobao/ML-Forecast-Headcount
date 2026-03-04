# Headcount Forecasting with Machine Learning

Predicting firm-wide headcount for March 2026 using historical monthly data and a multi-model comparison approach.

## Objective

Build and evaluate four forecasting models on ~9 years of monthly headcount data, select the best performer via walk-forward validation, and generate a point estimate with a 95% confidence interval.

## Models

| Model | Approach | Test MAPE |
|-------|----------|-----------|
| **Ridge Regression** | Linear model with L2 regularization on engineered features | **0.61%** |
| XGBoost | Gradient-boosted trees on engineered features | 0.91% |
| Prophet | Additive decomposition with yearly seasonality | 1.63% |
| SARIMA | Classical seasonal ARIMA via auto-selection | 1.72% |

**Best model: Ridge Regression** with a test MAPE of 0.61% on the held-out 6-month window.

## Feature Engineering

16 features organized in three tiers:

- **Tier 1 (Essential):** Lagged MoM changes (1, 3, 5, 12), rolling means (3, 6, 12-month), cyclical month encoding (sin/cos), polynomial trend
- **Tier 2 (Recommended):** Rolling volatility, YoY change, EWMA momentum, detrended residuals
- **Tier 3 (Optional):** Acceleration (second difference)

## Methodology

1. **EDA** — STL decomposition, ACF/PACF analysis, seasonal heatmaps, YoY growth trends
2. **Data prep** — Structural break detection and exclusion (pre-Feb 2017 data removed)
3. **Validation** — Walk-forward one-step-ahead forecasting on a 6-month holdout (Sep 2025 -- Feb 2026)
4. **Final forecast** — All models retrained on full dataset; ensemble average included alongside individual predictions

## Project Structure

```
.
├── headcount_forecast.ipynb   # Full analysis notebook (EDA, modeling, evaluation)
├── Headcount Data.csv         # Monthly headcount data
├── Headcount_Forecast_Report.md  # Written summary report
└── README.md
```

## Key Results

- **March 2026 forecast (Ridge):** 36,729 (95% CI: 36,456 -- 37,002)
- **Ensemble forecast:** 35,864 (95% CI: 35,356 -- 36,361)
- Ridge and XGBoost significantly outperformed the statistical models (SARIMA, Prophet) on this dataset

## Tech Stack

- **Python** (pandas, NumPy, scikit-learn, XGBoost, statsmodels, Prophet, pmdarima)
- **Visualization:** matplotlib, seaborn

## How to Run

```bash
pip install pandas numpy scikit-learn xgboost statsmodels prophet pmdarima matplotlib seaborn
jupyter notebook headcount_forecast.ipynb
```
