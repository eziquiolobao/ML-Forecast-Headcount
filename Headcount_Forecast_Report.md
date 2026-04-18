# Headcount Forecast Report — March 2026

## What Is This Project?

This project uses historical employee headcount data to predict how many employees the firm will have next month (March 2026). Instead of relying on gut feeling or manual estimates, we train four different forecasting methods, test each one against recent real data, and compare them side by side.

**Bottom line: we predict the firm will have approximately 34,600–35,500 employees in March 2026**, with an ensemble point estimate of **35,132** and the best individual model (Prophet) forecasting **34,609** (95% confidence range: 34,112 – 35,162). That is roughly in line with — or slightly below — February's 35,425.

---

## A Note on This Version of the Report

An earlier version of this work reported that Ridge Regression was the clear winner at a **0.61% error rate** and projected **36,729** employees for March 2026. That result turned out to be too good to be true. A review of the modeling pipeline uncovered two sources of **look-ahead leakage** — places where the models were accidentally given a peek at the answers they were supposed to predict. Once both leaks were closed, the four models converged to a much tighter band of 1.6–1.8% error, and Prophet narrowly took the top spot.

The two leaks were:

1. **The linear-trend feature was fit on the full dataset**, including the months we were supposedly "hiding" from the model during testing.
2. **Several engineered features included the current month's headcount** when predicting that same month's change (e.g. the 3-month rolling average at March included March itself).

Both issues are now fixed. See Section 4 and Section 5b for details.

---

## Section-by-Section Walkthrough

### 1. Setup & Imports

The "toolbox" section. Loads the Python libraries used to read data, do math, draw charts, and run the forecasting models. No analysis happens here — it is pure preparation.

---

### 2. Data Loading & Cleaning

We load the raw headcount file, which contains **111 monthly snapshots** from December 2016 to February 2026. Each row is one month and reports exactly how many employees the firm had at that point.

**An important decision was made here:** headcount dropped sharply between January 2017 (~24,826) and February 2017 (~21,162) — a loss of about 3,664 people in a single month. This was driven by a known business event (such as a divestiture or reorganization), not by ordinary hiring or attrition. Including that break would confuse the models, so we **trimmed everything before February 2017**, leaving **109 clean monthly observations**.

After trimming, the data has:
- No missing values
- No duplicate months
- A continuous monthly timeline from Feb 2017 to Feb 2026

---

### 3. Exploratory Data Analysis (EDA)

Before building any model, we first need to *understand* the data. This section produces several charts and statistics that expose the patterns hidden in the numbers.

#### Headcount Over Time
A simple line chart from Feb 2017 to Feb 2026. The firm grew from about **21,162 to 35,425 employees** — a 67% increase over 9 years — but the growth was uneven: a dip in 2017–2018, slow growth in 2019–2020, strong acceleration from 2021 onward, and a flattening in the most recent months.

#### Month-over-Month Changes
Green bars are months where the firm added employees; red bars are months it lost some. On average, the firm added about **132 employees per month**, with wide swings — some months saw large gains, others notable losses.

#### Seasonal Decomposition (STL)
This technique splits the series into three hidden components:
- **Trend:** the long-term direction (clearly upward)
- **Seasonal:** a repeating yearly pattern
- **Residual:** leftover noise — random fluctuations with no clear pattern

It helps us separate *why* headcount moves: overall trajectory, predictable seasonality, or one-off variation.

#### ACF / PACF Charts
These statistical tools answer: *"If headcount changed a lot this month, does that help predict future months?"* The strongest finding: **changes from 5 months ago have the highest correlation** with the current month's change — consistent with a hiring pipeline that takes roughly 5 months from decision to headcount.

#### Seasonal Heatmap
A color-coded grid of monthly changes by month and year, exposing which calendar months tend to produce the biggest gains or losses.

#### Year-over-Year Growth Rate
The percentage change versus the same month one year prior. It highlights distinct growth "eras" — slow early years, rapid acceleration, then recent moderation.

#### Summary Statistics
Key numbers:
- Current headcount (Feb 2026): **35,425**
- All-time low in trimmed data: **19,407** (Apr 2018)
- All-time high: **35,521** (Oct 2025)
- Recent average monthly change (last 3 months): **+288**

---

### 4. Feature Engineering

"Feature engineering" means creating additional data inputs from the raw headcount numbers to help the models make better predictions. Think of it as giving each model extra context clues.

**Critical convention:** every feature on row `t` only uses data through row `t-1`. In other words, the features available when predicting March 2026 contain information from February and earlier — never March itself. This sounds obvious, but the original version of this notebook violated it in several places (see Section 4a below), which is what inflated the earlier results.

We group the features into three tiers:

#### Tier 1 — Essential

| Feature | What It Means (Plain English) |
|---------|-------------------------------|
| **Lagged monthly changes** (1, 3, 5, 12 months) | "What was the net change 1, 3, 5, and 12 months ago?" The 5-month lag was the strongest single predictor in the ACF analysis. |
| **Rolling averages of headcount** (3, 6, 12 months) | "What's the average headcount over the 3/6/12 months *before* this one?" Smooths out noise and reveals direction. |
| **Month encoding** (sin / cos) | "What month of the year is it?" Encodes the calendar in a way that treats December and January as neighbors, not opposites. |
| **Trend** (linear and squared) | "How far along are we in time?" Captures the underlying growth trajectory and whether it is speeding up or slowing down. |

#### Tier 2 — Recommended

| Feature | What It Means |
|---------|---------------|
| **Rolling volatility** (6 months) | "How turbulent were the 6 months leading up to this one?" Tells the model whether we're in a calm or erratic regime. |
| **Year-over-year change** | "How much higher was headcount *last month* compared to the same month a year earlier?" |
| **EWMA momentum** | Recent momentum, with more weight on the most recent months — a rolling average that emphasizes "what's happening now." |
| **Detrended previous headcount** | "After removing the overall growth curve, is the prior month above or below where the trend line says we should be?" Useful for catching cyclical ups and downs. |

#### Tier 3 — Optional

| Feature | What It Means |
|---------|---------------|
| **Acceleration** | "Is the rate of change itself changing?" Helps detect turning points where growth is starting to slow or pick up. |

In total, **16 features**. After dropping warmup rows needed to compute 12-month lags and the past-only rolling windows, we have **96 usable monthly observations** (March 2018 – February 2026).

---

### 4a. The Leakage Fix (What Changed From the Previous Version)

In the original notebook, several "past-looking" features actually used the current month's headcount in their calculation:

| Feature (original) | Problem |
|--------------------|---------|
| `ma_3` (3-month rolling average) | Included the current month in the window |
| `ewma_mom` (momentum) | Included the current MoM change |
| `yoy_change` | Defined as current Hc − Hc 12 months ago |
| `rolling_std_6m` | Included the current MoM change in the standard deviation |
| `acceleration` | Involved the current MoM change |
| `detrended` | Current Hc minus trend at current time |

When the model was asked to predict *this month's* change, these features were literally handing over this month's headcount. Ridge Regression in particular latched onto that signal and posted a misleading 0.61% error.

The fix: every feature above was recomputed with a 1-month shift so it only contains data through the previous month. The inference cell for March 2026 was also aligned to the same convention (e.g. year-over-year now uses Feb 2026 vs Feb 2025, not March 2026 vs March 2025).

A second, narrower leak involved the **linear-trend feature (`detrended`)**, which fit its coefficients on the full dataset — including the "held-out" test months. That was fixed by recomputing the trend coefficients inside each training window, never touching the test data. See Section 5b.

---

### 5. Train / Test Split

To test whether the models actually work, we split the data to simulate real-world use:

- **Training set (90 months):** March 2018 – August 2025 — the models learn from this
- **Test set (6 months):** September 2025 – February 2026 — hidden from the models, used only to score their predictions

Because we already know the true headcount for those 6 months, we can measure accuracy directly.

---

### 5b. Hyperparameter Tuning (TimeSeriesSplit)

The previous version hardcoded the XGBoost and Ridge hyperparameters (tree depth, regularization strength, etc.). This time we **tune them automatically** using `TimeSeriesSplit`, a cross-validation scheme designed for time series.

**How it works:** the training set is split into 5 expanding windows — train on months 1–20, test on 21–34; train on 1–34, test on 35–48; and so on. For each combination of hyperparameters we score the model on every window, average the error, and pick the combination with the lowest average error.

Two important details:

1. We tune **only on the training set** (March 2018 – Aug 2025). The 6-month test set is never touched during tuning, so it stays a clean out-of-sample evaluation.
2. Inside every fold, the `detrended` feature's trend line is refit **only on that fold's training data** — the leak fix from Section 4a.

The tuner selected:
- **XGBoost:** 100 trees, max depth 2, learning rate 0.03
- **Ridge:** regularization strength α = 250

Both models ended up preferring more regularization than the original hardcoded values — which is what you'd expect once the "cheat sheet" features were removed and the models had to do honest work.

---

### 6. Model 1 — SARIMA

**What it is:** SARIMA (Seasonal AutoRegressive Integrated Moving Average) is a classic statistical forecasting method. It looks at the series' own past values and seasonal structure to project forward.

**How it works in simple terms:** *"Next month's headcount is a function of the last few months, with a seasonal adjustment and a correction for the trend."* The `auto_arima` routine automatically picks the best parameter combination.

**How we tested it:** Walk-forward — predict September 2025, reveal the actual answer, predict October, reveal, and so on for all 6 test months. This is how the model would actually be used month to month.

**Results:**

| Metric | Value |
|--------|-------|
| Average error (MAE) | 600 employees |
| Percentage error (MAPE) | **1.72%** |

---

### 7. Model 2 — Prophet

**What it is:** Prophet is a forecasting library from Meta (Facebook), designed for business time series with trend and seasonality.

**How it works in simple terms:** it decomposes the series into a long-term growth curve and repeating seasonal effects, then projects both forward.

**Results:**

| Metric | Value |
|--------|-------|
| Average error (MAE) | 574 employees |
| Percentage error (MAPE) | **1.63%** |

Prophet edged out the other three models by a small margin.

---

### 8. Model 3 — XGBoost

**What it is:** XGBoost is a machine-learning algorithm that dominates many data-science competitions. Unlike SARIMA or Prophet, it has no inherent understanding of time — it works off whatever features we hand it (the 16 engineered features from Section 4).

**How it works in simple terms:** it builds hundreds of small decision trees, where each new tree focuses on correcting the mistakes of the previous ones. The ensemble of trees together produces the prediction.

**What it predicts:** instead of predicting the headcount level directly, it predicts the *monthly change*. We then add the change to last month's known headcount to get the final number.

**Results:**

| Metric | Value |
|--------|-------|
| Average error (MAE) | 637 employees |
| Percentage error (MAPE) | **1.82%** |

This is a large swing from the previous version's 0.91% — essentially the entire gap was leakage. The notebook also produces a **feature importance chart** showing which of the 16 features the model relies on most.

---

### 9. Model 4 — Ridge Regression

**What it is:** Ridge Regression is a straightforward linear method. It fits a weighted combination of the input features, but adds a penalty ("regularization") that prevents any single feature from dominating.

**How it works in simple terms:** it takes all 16 engineered features, multiplies each by a learned weight, and sums them to predict next month's change. Regularization keeps the weights small and the model stable.

**Results:**

| Metric | Value |
|--------|-------|
| Average error (MAE) | 594 employees |
| Percentage error (MAPE) | **1.70%** |

Ridge is no longer the runaway winner it appeared to be in the original version. After the leakage fix it performs in line with SARIMA and Prophet. The notebook also shows a **coefficient chart** indicating which features push the prediction up (positive) or down (negative).

---

### 10. Model Comparison

| Model | RMSE | MAE | MAPE |
|-------|------|-----|------|
| **Prophet** | 752 | 574 | **1.63%** |
| Ridge | 734 | 594 | 1.70% |
| SARIMA | 712 | 600 | 1.72% |
| XGBoost | 763 | 637 | 1.82% |

**What these metrics mean:**
- **RMSE (Root Mean Squared Error):** average error magnitude, with large misses penalized more heavily. Lower is better.
- **MAE (Mean Absolute Error):** average error in raw employee counts. Lower is better.
- **MAPE (Mean Absolute Percentage Error):** average error as a percentage of the true value. The easiest metric to interpret — **1.63% means the model is off by about 16 in every 1,000 employees.**

**Winner: Prophet**, though only narrowly. All four models now sit within a **~0.2 percentage point band**, which is the expected behavior for a univariate monthly series with ~96 training rows. No model has a meaningful edge — a sign that the models are doing honest work on the available signal.

The notebook also produces:
- **Bar charts** comparing all three metrics visually
- **An overlay chart** showing actual headcount vs. each model's predictions over the 6-month test period

---

### 11. Final Forecast — March 2026

All four models are retrained on the **complete dataset** (through Feb 2026) before generating the March 2026 prediction.

| Model | Prediction | 95% Confidence Range |
|-------|-----------|----------------------|
| **Prophet (best)** | **34,609** | **34,112 – 35,162** |
| SARIMA | 35,398 | 34,218 – 36,579 |
| XGBoost | 35,020 | 34,240 – 35,801 |
| Ridge | 35,502 | 34,322 – 36,683 |
| **Ensemble (average)** | **35,132** | **34,223 – 36,056** |

**Interpretation of the confidence range:** based on Prophet, we are 95% confident the March 2026 actual will fall between **34,112 and 35,162**. Note how much the four models now agree — all four point estimates span less than **900 employees**, compared to a 2,000+ gap in the original report.

**The ensemble** is the simple average of all four model forecasts. It offers robustness: if any single model is biased, the average tends to split the difference.

**Predicted change vs. Feb 2026:**
- Prophet: **−816** (slight decline)
- SARIMA: **−27** (essentially flat)
- XGBoost: **−405** (slight decline)
- Ridge: **+77** (essentially flat)
- Ensemble: **−293** (slight decline)

This is a material change of message from the original version, which projected a **+1,304** jump. The previous estimate was almost entirely driven by the leaked features giving Ridge an artificially strong signal. With honest features, every model sees a recent plateau / mild cooling, and the forecasts reflect that.

---

### 12. Summary & Recommendations

**Best model:** Prophet (1.63% test error)
**March 2026 prediction (Prophet):** ~34,609 employees
**March 2026 prediction (ensemble):** ~35,132 employees
**Confidence interval (Prophet):** 34,112 – 35,162

**Key assumptions & risks:**
- The forecast assumes business continues as usual — no major reorganizations, acquisitions, layoffs, or hiring freezes
- This is a **univariate** model — it uses only historical headcount, not planned hiring targets, attrition projections, or economic indicators
- Pre-2017 data was excluded due to a known structural break
- Confidence intervals may be optimistic during regime changes (e.g. sudden hiring freezes)

**Recommendations going forward:**
1. **Retrain monthly** by adding the latest headcount data point
2. **Track accuracy** by comparing each month's prediction to the actual — watch for sustained drift
3. **Consider adding HR-pipeline signals** (open offers, expected attrition) — these would likely push accuracy well below the current 1.6% floor
4. **Investigate any month** where actual differs from the prediction by more than 2% — that magnitude signals a potential regime shift
5. **Audit feature engineering quarterly** for look-ahead leakage whenever new features are added — this project is a good case study in why

---

## Glossary

| Term | Meaning |
|------|---------|
| **Headcount** | Total number of employees at the firm at a given point in time |
| **MoM (Month-over-Month)** | Change from one month to the next |
| **YoY (Year-over-Year)** | Change compared to the same month one year earlier |
| **MAPE** | Mean Absolute Percentage Error — average prediction error as a percentage |
| **MAE** | Mean Absolute Error — average prediction error in raw employee counts |
| **RMSE** | Root Mean Squared Error — similar to MAE but penalizes large errors more |
| **Confidence Interval** | A range within which the actual value is expected to fall, at a stated confidence level (95%) |
| **Feature Engineering** | Creating new data inputs from raw data to help models make better predictions |
| **Walk-Forward Validation** | Predicting one step ahead, revealing the answer, then predicting the next — simulating real-world monthly use |
| **TimeSeriesSplit** | A cross-validation scheme for time series that always trains on the past and validates on the future |
| **Look-ahead Leakage** | A modeling mistake where the model is accidentally given information from the future it is supposed to predict; inflates test scores and misleads users |
| **Ensemble** | Combining predictions from multiple models (usually by averaging) for more robust forecasts |
