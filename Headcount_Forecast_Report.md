# Headcount Forecast Report — March 2026

## What Is This Project?

This project uses historical employee headcount data to predict how many employees the firm will have next month (March 2026). Instead of relying on gut feeling or manual estimates, we used four different mathematical forecasting methods, tested them against real data, and picked the one that performed best.

**Bottom line: We predict the firm will have approximately 86,950 employees in March 2026** — an increase of about 239 people from February's 86,711.

---

## Section-by-Section Walkthrough

### 1. Setup & Imports

This is the "toolbox" section. Before we can do any analysis, we need to load the software libraries (think of them as specialized calculators) that handle things like reading data files, doing math, creating charts, and running the forecasting models. Nothing interesting happens here — it's just preparation.

---

### 2. Data Loading & Cleaning

We start by loading the raw headcount file, which contains **111 monthly snapshots** from December 2016 to February 2026. Each row is one month and tells us exactly how many employees the firm had at that point.

**An important decision was made here:** We noticed a sudden, large drop in headcount between January 2017 (~59,300) and February 2017 (~51,900) — a loss of about 7,400 people in a single month. This was caused by a known business event (such as a divestiture or reorganization), not by normal hiring/attrition patterns. Including this abnormal period would confuse the models, so we **trimmed everything before February 2017**, leaving us with **109 clean monthly observations** to work with.

After trimming, the data has:
- No missing values
- No duplicate months
- A continuous monthly timeline from Feb 2017 to Feb 2026

---

### 3. Exploratory Data Analysis (EDA)

Before building any models, we first need to *understand* the data. This section creates several charts and statistics to reveal the patterns hidden in the numbers.

#### Headcount Over Time
A simple line chart showing headcount from Feb 2017 to Feb 2026. The overall story is clear: the firm grew from about **51,900 employees to 86,700** — a 67% increase over 9 years. However, growth wasn't steady. There was a dip in 2017–2018, slow growth in 2019–2020, and then strong acceleration from 2021 onward.

#### Month-over-Month Changes
Instead of looking at the total headcount, this chart shows *how much headcount changed* each month (the net gain or loss). Green bars mean the firm added employees that month; red bars mean it lost employees. On average, the firm added about **323 employees per month**, but with wide variation — some months saw gains of over 1,700 while others had losses of nearly 650.

#### Seasonal Decomposition (STL)
This is a technique that breaks the headcount data into three hidden components:
- **Trend:** The long-term direction (clearly upward)
- **Seasonal:** A repeating yearly pattern (for example, if hiring tends to spike every January and dip every summer)
- **Residual:** The leftover "noise" — random fluctuations that don't follow any pattern

This helps us understand *why* headcount changes: is it because of the overall growth trajectory, a predictable seasonal cycle, or just random month-to-month variation?

#### ACF / PACF Charts
These are statistical tools that answer: "If headcount changed a lot in one month, does that help predict what will happen in future months?" The key finding was that **changes from 5 months ago are the strongest predictor** of what happens this month. This likely reflects the firm's hiring pipeline — it takes roughly 5 months for hiring decisions to show up in the headcount numbers.

#### Seasonal Heatmap
A color-coded grid showing headcount changes by month and year. This reveals which months of the year tend to see the biggest gains or losses. For example, some months consistently show stronger hiring activity than others.

#### Year-over-Year Growth Rate
This chart shows the percentage growth compared to the same month one year ago. It clearly highlights the different growth "eras" — slow growth in the early years, followed by rapid acceleration, and then a moderation in recent months.

#### Summary Statistics
Key numbers at a glance:
- Current headcount (Feb 2026): **86,711**
- All-time low in our data: **48,512** (May 2018)
- All-time high: **86,719** (Nov 2025)
- Recent average monthly change (last 3 months): **-3** (essentially flat)

---

### 4. Feature Engineering

This is one of the most important sections. "Feature engineering" means creating new data points from the existing headcount numbers that help the models make better predictions. Think of it like giving the models additional context clues.

We organized the features into three tiers based on how useful they are:

#### Tier 1 — Essential Features
These are the most important clues we give the models:

| Feature | What It Means (Plain English) |
|---------|-------------------------------|
| **Lagged changes (1, 3, 5, 12 months)** | "What happened 1, 3, 5, and 12 months ago?" — Past changes help predict future changes. The 5-month lag was the single strongest predictor. |
| **Rolling averages (3, 6, 12 months)** | "What's the average headcount over the last 3/6/12 months?" — Smooths out noise to reveal the true direction. |
| **Month encoding (sin/cos)** | "What month of the year is it?" — Captures seasonal hiring patterns (e.g., January tends to be a big hiring month) without treating December and January as completely unrelated. |
| **Trend (linear & squared)** | "How far along are we in time?" — Captures the overall upward growth trajectory, including whether growth is speeding up or slowing down. |

#### Tier 2 — Recommended Features

| Feature | What It Means (Plain English) |
|---------|-------------------------------|
| **Rolling volatility** | "How unpredictable have the last 6 months been?" — Tells the model whether we're in a stable period or a turbulent one. |
| **Year-over-year change** | "How much higher is headcount compared to this time last year?" — Captures the annual growth rate. |
| **EWMA momentum** | "What's the recent momentum, with more weight on the last few months?" — Like a rolling average, but gives more importance to what happened recently. |
| **Detrended headcount** | "After removing the overall growth trend, are we above or below where we'd expect to be?" — Helps spot cyclical ups and downs. |

#### Tier 3 — Optional Feature

| Feature | What It Means (Plain English) |
|---------|-------------------------------|
| **Acceleration** | "Is the rate of change itself changing?" — Helps detect turning points, like when growth starts slowing down or picking up. |

In total, we created **16 features**. After accounting for the warmup period needed to calculate features like 12-month lags and rolling averages, we had **96 usable monthly data points** (March 2018 through February 2026).

---

### 5. Train / Test Split

To test whether our models actually work, we can't just train them on all the data and call it a day — we need to simulate a real-world scenario. So we split the data:

- **Training set (90 months):** March 2018 through August 2025 — the models learn from this data
- **Test set (6 months):** September 2025 through February 2026 — we hide this data from the models and ask them to predict it

Since we already know the actual headcount for those 6 test months, we can directly measure how accurate each model's predictions are. This gives us confidence that the model will also work well for March 2026, which we truly don't know yet.

---

### 6. Model 1 — SARIMA

**What it is:** SARIMA (Seasonal AutoRegressive Integrated Moving Average) is a classic statistical forecasting method that has been used for decades. It looks at the data's own past values and seasonal patterns to project forward.

**How it works in simple terms:** It's like saying "headcount next month will be based on what happened in recent months, adjusted for the time of year, plus a correction for the overall trend." The model automatically selects the best combination of parameters to fit the data.

**How we tested it:** We used a "walk-forward" approach — we predicted September 2025, then revealed the actual answer, predicted October, revealed the answer, and so on for all 6 test months. This simulates how the model would be used in real life.

**Results:**
| Metric | Value |
|--------|-------|
| Average error (MAE) | 170 employees |
| Percentage error (MAPE) | 0.20% |

A 0.20% error rate means the model's predictions were off by about 170 people out of ~86,000 — quite good, but not the best performer.

---

### 7. Model 2 — Prophet

**What it is:** Prophet is a forecasting tool developed by Facebook (now Meta). It was designed to handle business time series data with trends and seasonal patterns.

**How it works in simple terms:** It breaks the data into a long-term growth curve and recurring seasonal effects (things that happen every year at the same time), then projects both into the future.

**Results:**
| Metric | Value |
|--------|-------|
| Average error (MAE) | 1,060 employees |
| Percentage error (MAPE) | 1.23% |

Prophet was the **weakest performer** in our test, with predictions off by about 1,060 employees on average. This is likely because Prophet works better with longer datasets and more pronounced seasonal patterns than what our data offers.

---

### 8. Model 3 — XGBoost

**What it is:** XGBoost (Extreme Gradient Boosting) is a machine learning algorithm that is widely used in data science competitions and real-world applications. Unlike SARIMA and Prophet, it doesn't inherently "understand" time series — instead, it uses the engineered features we created in Section 4 to learn patterns.

**How it works in simple terms:** It builds hundreds of simple decision trees (like flowcharts), where each new tree focuses on correcting the mistakes of the previous ones. Together, they form a powerful prediction system.

**What it predicts:** Instead of predicting the headcount number directly, it predicts the *monthly change* (how many people will be added or lost), then we add that to the last known headcount to get the final number.

**Results:**
| Metric | Value |
|--------|-------|
| Average error (MAE) | 120 employees |
| Percentage error (MAPE) | 0.14% |

XGBoost performed very well — second best overall. The notebook also includes a **feature importance chart** showing which of our 16 engineered features the model found most useful for making predictions.

---

### 9. Model 4 — Ridge Regression

**What it is:** Ridge Regression is a straightforward statistical method. It draws a "best fit" line through the data, but with a built-in safeguard (called "regularization") that prevents it from overreacting to noise in the data.

**How it works in simple terms:** It takes all 16 engineered features and finds the best combination of weights for each one to predict next month's headcount change. The regularization ensures no single feature dominates the prediction, which makes it more stable and reliable.

**Results:**
| Metric | Value |
|--------|-------|
| Average error (MAE) | 73 employees |
| Percentage error (MAPE) | 0.08% |

Ridge Regression was the **best performer** — its predictions were off by only 73 employees on average out of ~86,000. That's an error rate of less than one-tenth of one percent.

The notebook includes a **coefficient chart** showing how much each feature influences the prediction (positive = pushes headcount up, negative = pushes it down).

---

### 10. Model Comparison

This section puts all four models side by side so we can clearly see which one won.

| Model | RMSE | MAE | MAPE |
|-------|------|-----|------|
| **Ridge** | 85 | 73 | **0.08%** |
| XGBoost | 151 | 120 | 0.14% |
| SARIMA | 224 | 170 | 0.20% |
| Prophet | 1,081 | 1,060 | 1.23% |

**What these metrics mean:**
- **RMSE (Root Mean Squared Error):** The average size of the prediction errors, but it penalizes large misses more heavily. Lower is better.
- **MAE (Mean Absolute Error):** The average size of the prediction errors in raw numbers (employees). Lower is better.
- **MAPE (Mean Absolute Percentage Error):** The average error as a percentage of the actual value. This is the easiest metric to interpret — **0.08% means the model was off by less than 1 in every 1,000 employees.**

The section also includes:
- **Bar charts** comparing all three metrics visually
- **An overlay chart** showing actual headcount vs. each model's predictions over the 6-month test period

**Winner: Ridge Regression**, with the lowest error across all three metrics.

---

### 11. Final Forecast — March 2026

Now that we know Ridge is the best model, we **retrain all four models on the complete dataset** (not just the training portion) to maximize the information available, and then generate the March 2026 prediction.

| Model | Prediction | 95% Confidence Range |
|-------|-----------|----------------------|
| **Ridge (Best)** | **86,950** | **86,798 – 87,102** |
| XGBoost | 86,851 | 86,833 – 86,869 |
| SARIMA | 86,808 | 85,961 – 87,655 |
| Prophet | 86,337 | 85,910 – 86,796 |
| **Ensemble (Average)** | **86,737** | **86,375 – 87,106** |

**What the confidence range means:** We are 95% confident that the actual March 2026 headcount will fall somewhere between ~86,798 and ~87,102 (based on Ridge). Think of it as a margin of error.

**The Ensemble** is simply the average of all four models' predictions. Averaging across models can sometimes be more robust than relying on a single model, especially if future conditions change.

All four models agree that headcount will be in the **86,300 – 87,000 range**, which gives us strong confidence in the forecast. The agreement across very different methods is reassuring.

---

### 12. Summary & Recommendations

This final section consolidates everything into an executive-level summary:

- **Best model:** Ridge Regression (0.08% error rate on recent data)
- **March 2026 prediction:** ~86,950 employees (up ~239 from February)
- **Confidence interval:** 86,798 to 87,102

**Key assumptions to be aware of:**
- The forecast assumes business continues as usual — no major reorganizations, acquisitions, layoffs, or hiring freezes
- The model only uses historical headcount data; it does not account for planned hiring targets, attrition projections, or economic conditions
- The early data (before 2017) was excluded due to a known structural change

**Recommendations for going forward:**
1. **Retrain the model monthly** by adding the latest headcount data point
2. **Track accuracy** by comparing each month's prediction to the actual result
3. **Consider adding HR pipeline data** (open offers, expected attrition) for even better accuracy
4. **Investigate any month** where the actual headcount differs from the prediction by more than 2% — this could signal a shift in trends

---

## Glossary

| Term | Meaning |
|------|---------|
| **Headcount** | The total number of employees at the firm at a given point in time |
| **MoM (Month-over-Month)** | The change from one month to the next |
| **YoY (Year-over-Year)** | The change compared to the same month one year ago |
| **MAPE** | Mean Absolute Percentage Error — the average prediction error expressed as a percentage |
| **MAE** | Mean Absolute Error — the average prediction error in absolute numbers (employees) |
| **RMSE** | Root Mean Squared Error — similar to MAE but penalizes large errors more |
| **Confidence Interval** | A range of values within which we expect the actual result to fall, with a stated level of confidence (95%) |
| **Feature Engineering** | The process of creating new data inputs (features) from raw data to help models make better predictions |
| **Walk-Forward Validation** | A testing method where we predict one month at a time, reveal the answer, then predict the next — simulating real-world use |
| **Ensemble** | Combining predictions from multiple models (usually by averaging) to get a more robust forecast |
