# California Housing — Exploratory Data Analysis (EDA)

End-to-end EDA and linear-regression project on the California Housing
dataset: predicting median house value from district-level features.

> 🚧 Work in progress — built step by step.

## 📋 Project Description
This project explores the California Housing dataset (17,000 districts, 9 numeric
features) to extract insights about housing prices and build a baseline
linear-regression model predicting `median_house_value`.

## 🛠️ Tech Stack
Python · Pandas · NumPy · Matplotlib · Seaborn · scikit-learn · ydata-profiling

## 📁 Project Structure

```
california-housing-eda/
├── data/            # raw dataset (read-only)
├── notebook/        # Jupyter analysis (eda_anlaysis.ipynb)
├── outputs/         # cleaned data & generated reports
├── src/             # script version of the analysis (eda.py, shared with the notebook)
├── tests/           # unit tests (pytest)
├── requirements.txt
└── README.md
```

## ⚙️ Installation
```bash
conda create --name california python=3.11
conda activate california
pip install -r requirements.txt
```

## 🔍 Analysis Workflow
- [x] **Step 0** — Setup & first look at the data
- [x] **Step 1a** — Data integrity checks (missing values, duplicates, dtypes)
- [x] Step 1b — Outlier detection (IQR method)
- [x] Step 2 — Descriptive statistics & correlation
- [x] Step 3 — Visualizations
- [x] Step 4 — Linear regression model
- [ ] Step 5 — Export & HTML report

## 🧹 Cleaning Decisions

### Missing values & duplicates
The dataset contains **no missing values and no duplicates** — a sanity check
that's still part of the pipeline so the code remains robust on future data.

### Outliers (IQR method)
Outliers were detected on every numeric column using Tukey's 1.5 × IQR rule.
Roughly **5–6%** of districts qualify as outliers on `total_rooms`,
`total_bedrooms`, `population` and `households`. About **5%** of
`median_house_value` outliers correspond to the dataset's capping at $500,001.

**Decision: outliers were kept.** These extreme districts represent real
high-density urban areas (e.g. Los Angeles, San Francisco). Dropping them
would (1) discard up to ~20% of the data, (2) bias the model toward
average-sized districts, and (3) ignore the most economically important
markets. The impact will be re-evaluated visually via the residuals plot
in Step 4 — **confirmed in Step 4** (see below).

## 📊 Findings

### Step 2 — Descriptive statistics & correlation
- **`median_income` is by far the strongest predictor** (r = 0.69); no other feature reaches |r| = 0.3.
- Engineered ratio **`bedrooms_per_room`** (r = −0.26) beats every raw count: raw counts measure district *size*, ratios describe the *homes*.
- **Multicollinearity**: rooms, bedrooms, households and population are near-duplicates (r > 0.9).
- The target is **right-skewed and capped**: mean 207k $ vs median 180k $, and **814 districts (4.8 %) sit at 500,001 $**.

### Step 3 — Visualizations
| | |
|---|---|
| ![Target distribution](outputs/figures/01_target_distribution.png) | ![Income vs value](outputs/figures/02_income_vs_value.png) |
| ![Geographic map](outputs/figures/03_geographic_map.png) | ![Correlation matrix](outputs/figures/04_correlation_heatmap.png) |

- **Location is the hidden driver**: expensive districts follow the coast. Median value is about **260k $ in the Bay Area, 212k $ around Los Angeles, 125k $ elsewhere**, which is not linear in longitude/latitude.
- **Two caps in the data**: house value (500,001 $, 814 districts) and income (15.0001, 38 districts). Peaks at round amounts (137,500 $, 162,500 $...) suggest bracketed values.
- `bedrooms_per_room` is strongly linked to income (r = −0.62), so its information partly overlaps.

### Step 4 — Linear regression model

80/20 split (`random_state=42`), 5-fold cross-validation on the training set, standardized features.

| Model | Test RMSE | Test MAE | Test R² | 5-fold CV RMSE |
|---|---|---|---|---|
| Baseline (always the mean) | 117,421 $ | 92,772 $ | 0.00 | – |
| **Linear regression, 8 features** | **68,078 $** | **49,983 $** | **0.664** | **70,049 ± 1,860 $** |
| Linear regression, + 3 ratios | 67,472 $ | 49,206 $ | 0.670 | 70,992 ± 5,458 $ |

![Residuals](outputs/figures/05_residuals.png)

- The model **explains 66 % of the variance** and cuts the baseline error by 42 %, with no overfitting (CV and test errors are close). The ratios do not give a reliable gain (worse, less stable CV), so the final model keeps the 8 original features.
- **Income** is the main positive driver (+77k $ per standard deviation); **latitude/longitude** have large negative effects. Count coefficients have opposite signs because of multicollinearity and are not interpreted one by one.
- **The cap is the main weakness**: capped districts are underestimated by **116k $ on average** (RMSE 158k $ vs 60k $ for the others). Errors also grow with the value, and 16 predictions are negative.
- **Outlier decision confirmed**: training without the 9 % IQR outliers is slightly *worse* (68.8k $ vs 68.1k $), and removing capped districts from training does not help on the others (59.8k $ in both cases).
- **Next**: log-transformed target and non-linear models (random forest, gradient boosting) for the coastal effect.

