import numpy as np
import pandas as pd
import pytest

from src import eda


@pytest.fixture
def small_df():
    rng = np.random.default_rng(0)
    n = 300
    income = rng.uniform(1, 10, n)
    df = pd.DataFrame({
        "longitude": rng.uniform(-124, -114, n),
        "latitude": rng.uniform(32, 42, n),
        "housing_median_age": rng.integers(1, 52, n).astype(float),
        "total_rooms": rng.uniform(500, 5000, n),
        "population": rng.uniform(300, 3000, n),
        "households": rng.uniform(100, 1000, n),
        "median_income": income,
    })
    df["total_bedrooms"] = df["total_rooms"] * 0.2
    df[eda.TARGET] = 40_000 * income + rng.normal(0, 5_000, n)  # value driven by income
    return df


def test_add_features_ratios(small_df):
    out = eda.add_features(small_df)
    row = out.iloc[0]
    assert row["rooms_per_household"] == pytest.approx(row["total_rooms"] / row["households"])
    assert row["bedrooms_per_room"] == pytest.approx(0.2)
    assert "rooms_per_household" not in small_df.columns  # input not modified


def test_add_features_handles_division_by_zero(small_df):
    small_df.loc[0, "households"] = 0
    assert np.isnan(eda.add_features(small_df).loc[0, "rooms_per_household"])


def test_outliers_iqr_counts_extremes():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 1000]})
    summary = eda.detect_outliers_iqr(df, ["x"]).iloc[0]
    assert summary["n_outliers"] == 1
    assert summary["pct_outliers"] == 10.0


def test_correlation_ranks_income_first(small_df):
    assert eda.correlations_with_target(small_df).index[0] == "median_income"


def test_evaluate_perfect_prediction():
    metrics = eda.evaluate([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert metrics == {"rmse": 0.0, "mae": 0.0, "r2": 1.0}


def test_split_is_reproducible(small_df):
    a = eda.split(small_df, eda.BASE_FEATURES)[1]
    b = eda.split(small_df, eda.BASE_FEATURES)[1]
    assert a.index.equals(b.index)
    assert len(a) == 60


def test_linear_regression_beats_baseline(small_df):
    results = eda.compare_models(small_df).set_index("model")
    assert results.loc["Linear regression - 8 raw features", "rmse"] < results.loc["Baseline (mean)", "rmse"]
    assert results.loc["Linear regression - 8 raw features", "r2"] > 0.9
