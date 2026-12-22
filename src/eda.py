"""Script version of the analysis: cleaning, feature engineering, linear regression.

Run from the project root:
    python -m src.eda
It writes outputs/cleaned_data.csv and outputs/model_metrics.csv and prints the results.
The notebook imports the same functions, so both always give the same numbers.
"""
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "house.csv"
OUTPUT_DIR = ROOT / "outputs"

TARGET = "median_house_value"
PRICE_CAP = 500_001          # the dataset caps house values at this amount
RANDOM_STATE = 42
BASE_FEATURES = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
]
ENGINEERED_FEATURES = ["rooms_per_household", "bedrooms_per_room", "population_per_household"]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.drop_duplicates().reset_index(drop=True)


def detect_outliers_iqr(data: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Tukey 1.5 x IQR rule: count, percentage and bounds per column."""
    summary = []
    for col in columns:
        q1, q3 = data[col].quantile(0.25), data[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((data[col] < lower) | (data[col] > upper)).sum())
        summary.append({
            "column": col, "Q1": round(q1, 2), "Q3": round(q3, 2), "IQR": round(iqr, 2),
            "lower_bound": round(lower, 2), "upper_bound": round(upper, 2),
            "n_outliers": n_out, "pct_outliers": round(n_out / len(data) * 100, 2),
        })
    return pd.DataFrame(summary)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ratios that describe a typical home instead of a whole district.

    Raw counts (rooms, population...) mostly measure the *size* of a district;
    per-household ratios measure what the homes are like.
    """
    out = df.copy()
    out["rooms_per_household"] = df["total_rooms"] / df["households"]
    out["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    out["population_per_household"] = df["population"] / df["households"]
    return out.replace([np.inf, -np.inf], np.nan)


def correlations_with_target(df: pd.DataFrame) -> pd.Series:
    return df.corr(numeric_only=True)[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)


def split(df: pd.DataFrame, features: List[str], test_size: float = 0.2):
    """80/20 split with a fixed seed: the test set is never used for any decision."""
    return train_test_split(df[features], df[TARGET], test_size=test_size, random_state=RANDOM_STATE)


def build_model() -> Pipeline:
    # Scaling does not change linear-regression predictions, but makes coefficients comparable.
    return make_pipeline(StandardScaler(), LinearRegression())


def evaluate(y_true, y_pred) -> Dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def cross_val_rmse(model: Pipeline, X, y, folds: int = 5) -> Tuple[float, float]:
    cv = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scores = -cross_val_score(model, X, y, cv=cv, scoring="neg_root_mean_squared_error")
    return float(scores.mean()), float(scores.std())


def standardized_coefficients(model: Pipeline, features: List[str]) -> pd.Series:
    coefs = pd.Series(model[-1].coef_, index=features)
    return coefs.sort_values(key=abs, ascending=False)


def compare_models(df: pd.DataFrame) -> pd.DataFrame:
    """Baseline (always predict the mean) vs linear regression with and without engineered features."""
    data = add_features(df).dropna()
    rows = []
    for name, features in [
        ("Baseline (mean)", BASE_FEATURES),
        ("Linear regression - 8 raw features", BASE_FEATURES),
        ("Linear regression - + 3 ratios", BASE_FEATURES + ENGINEERED_FEATURES),
    ]:
        X_train, X_test, y_train, y_test = split(data, features)
        if name.startswith("Baseline"):
            pred = np.full(len(y_test), y_train.mean())
            cv_mean = cv_std = float("nan")
        else:
            model = build_model().fit(X_train, y_train)
            pred = model.predict(X_test)
            cv_mean, cv_std = cross_val_rmse(build_model(), X_train, y_train)
        rows.append({"model": name, **evaluate(y_test, pred), "cv_rmse_mean": cv_mean, "cv_rmse_std": cv_std})
    return pd.DataFrame(rows)


def main() -> None:
    df = load_data()
    data = add_features(df).dropna()
    OUTPUT_DIR.mkdir(exist_ok=True)
    data.to_csv(OUTPUT_DIR / "cleaned_data.csv", index=False)

    results = compare_models(df)
    results.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
    print(f"Rows: {len(data):,}  (capped at {PRICE_CAP:,}: {(data[TARGET] >= PRICE_CAP).mean():.1%})")
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
