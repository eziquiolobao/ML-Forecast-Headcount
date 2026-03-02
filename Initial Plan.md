     Headcount Forecasting — Prediction
                                                                                                                         
     Context
                                                                                                                         
     We need to predict the firm's headcount for March 2026 using ~9 years of monthly historical data. A known         
     structural break in early 2017 (divestiture/reorg) means we'll trim data before Feb 2017, leaving ~109 monthly
     observations (Feb 2017 – Feb 2026). The model is univariate — headcount history only.

     Deliverable

     A single Jupyter notebook: headcount_forecast.ipynb

     Data

     - Source: Headcount Data.csv (112 rows, 2 columns: Month, Headcount)
     - Usable range: Feb 2017 – Feb 2026 (~109 months) after trimming pre-break data
     - Target: Predict March 2026 headcount (one-step ahead)

     Key Data Patterns (from analysis)

     - Trend: Strong upward trajectory (R² = 0.89 for linear fit), but piecewise — flat/declining 2017–2019, growth
     accelerating 2020–2023, moderating recently
     - Seasonality: Moderate (YoY correlation = 0.34). January shows strong hiring spikes (+566 avg); summer months
     tend to be weaker
     - Momentum: Strongest autocorrelation at lag-5 (r = 0.528), followed by lag-3 (0.388) and lag-12 (0.340).
     Month-to-month changes are positively correlated (no mean reversion)
     - Volatility: MoM changes range from −1,703 to +7,402; rolling std ~200–880

     ---
     Notebook Structure (cell-by-cell)

     1. Setup & Imports

     - pandas, numpy, matplotlib, seaborn, statsmodels, sklearn, xgboost, prophet, pmdarima
     - Plotting config (firm-appropriate styling, figsize defaults)

     2. Data Loading & Cleaning

     - Load CSV, parse dates, sort chronologically, convert headcount to int
     - Trim data before Feb 2017
     - Set Month as DatetimeIndex with monthly frequency
     - Basic validation (no nulls, no duplicates, continuous date range)

     3. Exploratory Data Analysis

     - Time series plot — full headcount history with the structural break annotated
     - Post-trim time series plot — clean growth trajectory
     - Month-over-month change — distribution and trend of Δ headcount
     - Seasonal decomposition (STL) — trend, seasonal, residual components
     - ACF / PACF plots — inform ARIMA order selection and validate lag choices
     - Year-over-year growth rate — detect acceleration/deceleration phases
     - Seasonal heatmap — month-of-year vs. year grid showing MoM changes
     - Key stats summary (mean, std, min, max, recent growth rate)

     4. Feature Engineering

     Build a comprehensive feature matrix for the ML models (XGBoost, Linear Regression). Features are organized by
     tier based on data analysis:

     Tier 1 — Essential Features (backed by strong signals in the data)

     ┌──────────────┬─────────────────────────────────────────┬─────────────────────────────────────────────────────
     ────┐
     │   Feature    │               Description               │                      Justification
         │
     ├──────────────┼─────────────────────────────────────────┼─────────────────────────────────────────────────────
     ────┤
     │ mom_change   │ Month-over-month Δ headcount (first     │ Prediction target for ML models — more stationary
     than  │
     │              │ difference)                             │ raw levels
         │
     ├──────────────┼─────────────────────────────────────────┼─────────────────────────────────────────────────────
     ────┤
     │ lag_1_mom    │ MoM change at t-1                       │ Autocorrelation = 0.206; most recent signal
         │
     ├──────────────┼─────────────────────────────────────────┼─────────────────────────────────────────────────────
     ────┤
     │ lag_3_mom    │ MoM change at t-3                       │ Autocorrelation = 0.388; quarterly effect
         │
     ├──────────────┼─────────────────────────────────────────┼─────────────────────────────────────────────────────
     ────┤
     │ lag_5_mom    │ MoM change at t-5                       │ Strongest signal (r = 0.528); likely reflects hiring
         │
     │              │                                         │ cycle length
         │
     ├──────────────┼─────────────────────────────────────────┼─────────────────────────────────────────────────────
     ────┤
     │ lag_12_mom   │ MoM change at t-12                      │ Annual pattern (r = 0.340); same-month-last-year
     effect │
     ├──────────────┼─────────────────────────────────────────┼─────────────────────────────────────────────────────
     ────┤
     │ ma_3         │ 3-month rolling mean of headcount       │ Short-term trend direction
         │
     ├──────────────┼─────────────────────────────────────────┼─────────────────────────────────────────────────────
     ────┤
     │ ma_6         │ 6-month rolling mean of headcount       │ Medium-term trend direction
         │
     ├──────────────┼─────────────────────────────────────────┼─────────────────────────────────────────────────────
     ────┤
     │ ma_12        │ 12-month rolling mean of headcount      │ Long-term trend (smooths seasonality)
         │
     ├──────────────┼─────────────────────────────────────────┼─────────────────────────────────────────────────────
     ────┤
     │ sin_month    │ sin(2π × month / 12)                    │ Cyclical seasonal encoding — avoids dummy variable
     trap │
     ├──────────────┼─────────────────────────────────────────┼─────────────────────────────────────────────────────
     ────┤
     │ cos_month    │ cos(2π × month / 12)                    │ Paired with sin for full circular representation
         │
     ├──────────────┼─────────────────────────────────────────┼─────────────────────────────────────────────────────
     ────┤
     │ time_index   │ Linear integer index (0, 1, 2, ...)     │ Captures overall upward trend
         │
     ├──────────────┼─────────────────────────────────────────┼─────────────────────────────────────────────────────
     ────┤
     │ time_squared │ time_index²                             │ Captures non-linear (accelerating/decelerating)
     trend   │
     └──────────────┴─────────────────────────────────────────┴─────────────────────────────────────────────────────
     ────┘

     Tier 2 — Recommended Features (moderate-to-strong support)

     ┌────────────────┬──────────────────────────────────────┬──────────────────────────────────────────────────────
     ────┐
     │    Feature     │             Description              │                      Justification
         │
     ├────────────────┼──────────────────────────────────────┼──────────────────────────────────────────────────────
     ────┤
     │ rolling_std_6m │ 6-month rolling std of MoM changes   │ Captures volatility regimes (range 200–880); helps
     model │
     │                │                                      │  predict during stable vs. turbulent periods
         │
     ├────────────────┼──────────────────────────────────────┼──────────────────────────────────────────────────────
     ────┤
     │ yoy_change     │ headcount[t] − headcount[t−12]       │ Year-over-year delta; correlation = 0.34 with annual
         │
     │                │                                      │ cycle
         │
     ├────────────────┼──────────────────────────────────────┼──────────────────────────────────────────────────────
     ────┤
     │ ewma_mom       │ Exponentially weighted moving        │ Smoothed momentum; weights recent months more heavily
         │
     │                │ average of MoM changes (α=0.3)       │ than simple rolling average
         │
     ├────────────────┼──────────────────────────────────────┼──────────────────────────────────────────────────────
     ────┤
     │ detrended      │ Residual from linear trend fit       │ Isolates cyclical deviations from trend; helps model
         │
     │                │                                      │ focus on oscillations
         │
     └────────────────┴──────────────────────────────────────┴──────────────────────────────────────────────────────
     ────┘

     Tier 3 — Optional Features (add if model underfits)

     ┌────────────────┬─────────────────────────────────────────┬───────────────────────────────────────────────────
     ────┐
     │    Feature     │               Description               │                     Justification
         │
     ├────────────────┼─────────────────────────────────────────┼───────────────────────────────────────────────────
     ────┤
     │ acceleration   │ Second difference (change in MoM        │ Captures turning points between growth phases
         │
     │                │ change)                                 │
         │
     ├────────────────┼─────────────────────────────────────────┼───────────────────────────────────────────────────
     ────┤
     │ quarter        │ Quarter indicator (Q1–Q4)               │ Simpler seasonal grouping; use if sin/cos cause
         │
     │                │                                         │ issues
         │
     ├────────────────┼─────────────────────────────────────────┼───────────────────────────────────────────────────
     ────┤
     │ rolling_std_3m │ 3-month rolling std of MoM changes      │ Higher-frequency volatility signal
         │
     └────────────────┴─────────────────────────────────────────┴───────────────────────────────────────────────────
     ────┘

     Features NOT included (and why)

     - Raw lagged headcount (t-1, t-2, etc.) — near-perfect multicollinearity with trend (r > 0.99); would dominate
     other features and create unstable coefficients
     - Monthly dummy variables — with only ~9 years of data, 11 dummies risk overfitting; sin/cos encoding achieves
     the same with 2 features
     - External macro indicators — out of scope per user requirement (headcount only)

     Implementation notes

     - ML models will predict mom_change (first difference), then add to last known headcount to get the level
     forecast
     - All lag/rolling features use only past data (no future leakage)
     - Features requiring 12 months of history → effective training starts at Feb 2018

     5. Train/Test Split

     - Hold out last 6 months (Sep 2025 – Feb 2026) as the test set
     - Training: Feb 2018 – Aug 2025 (~91 months, after lag warmup)
     - Evaluate via rolling one-step-ahead forecasts on test set

     6. Model 1 — SARIMA

     - Use auto_arima (pmdarima) for order selection on (p,d,q)(P,D,Q,12)
     - Fit on training set, generate rolling one-step-ahead forecasts on test set
     - Record RMSE, MAE, MAPE on test set
     - Note: SARIMA uses raw headcount levels, not the engineered features

     7. Model 2 — Prophet

     - Fit Prophet with yearly seasonality, linear growth mode
     - Generate one-step-ahead forecasts on test set
     - Record RMSE, MAE, MAPE
     - Note: Prophet handles trend/seasonality internally

     8. Model 3 — XGBoost

     - Target: mom_change (month-over-month delta)
     - Features: Tier 1 + Tier 2 feature set
     - Walk-forward validation on the 6-month test window (retrain at each step)
     - Feature importance plot (SHAP or built-in)
     - Record RMSE, MAE, MAPE

     9. Model 4 — Linear Regression (Ridge)

     - Same target and feature set as XGBoost
     - Ridge regularization to handle multicollinearity among rolling features
     - Walk-forward validation
     - Coefficient analysis (which features drive the prediction)
     - Record RMSE, MAE, MAPE

     10. Model Comparison

     - Side-by-side table of RMSE, MAE, MAPE for all 4 models
     - Bar chart visualization of error metrics
     - Plot actual vs. predicted on the test set (all models overlaid)
     - Select best model based on MAPE (most interpretable for stakeholders)

     11. Final Forecast — March 2026

     - Retrain best model on all available data (Feb 2017 – Feb 2026)
     - Generate point prediction for March 2026
     - Generate 95% confidence/prediction interval
     - If top models are close: simple average ensemble of top 2–3
     - Print final result prominently with a clear summary table

     12. Summary & Recommendations

     - Markdown cell with:
       - Final prediction with confidence interval
       - Model selection rationale
       - Top predictive features and their influence
       - Key risks and assumptions
       - Recommendation for retraining cadence

     ---
     Key Design Decisions

     - Trim pre-Feb 2017: Structural break would distort trend estimation
     - Predict MoM change (not level) for ML models: More stationary target; avoids trend domination
     - Sin/cos month encoding over dummies: 2 features vs. 11; better for small dataset
     - Lag-5 inclusion: Strongest autocorrelation in data (r = 0.528) — likely reflects a hiring pipeline cycle
     - Tiered feature approach: Start lean (Tier 1), add complexity only if justified by validation performance
     - 6-month holdout: Recent enough to reflect current dynamics, large enough for meaningful evaluation
     - Walk-forward validation for ML models: Prevents data leakage
     - MAPE as primary metric: Percentage-based, intuitive for business stakeholders
     - Retrain on full data for final forecast: Maximizes information for production prediction

     Verification

     - Run all cells top-to-bottom (Restart & Run All)
     - Confirm test-set predictions are within reasonable error bounds (<1% MAPE target)
     - Sanity-check March 2026 prediction against recent trend (~86K–87K range)
     - Verify feature importance aligns with domain intuition
     - Verify confidence interval is reasonable (not too wide or narrow)

     Dependencies

     pip install pandas numpy matplotlib seaborn statsmodels scikit-learn xgboost prophet pmdarima