# ─────────────────────────────────────────────────────────────────────────────
# 0. Imports
# ─────────────────────────────────────────────────────────────────────────────
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# 1. CLI Argument Parsing
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Hourly Load Forecasting Pipeline — dynamic train/test with 2025 forecast"
    )
    parser.add_argument(
        "--load",
        type=str,
        default="data/actual_load.csv",
        help="Path to historical load CSV (datetime, load_mw)",
    )
    parser.add_argument(
        "--weather",
        type=str,
        default="data/actual_weather_all_ws.csv",
        help="Path to weather CSV (datetime, ws1_temp ... ws11_temp, avg_all_ws_temp)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="load_forecast_2025.csv",
        help="Path for the output forecast CSV",
    )
    parser.add_argument(
        "--train-start",
        type=str,
        default="2021-01-01",
        help="Training start date (YYYY-MM-DD format). Default: 2021-01-01",
    )
    parser.add_argument(
        "--train-end",
        type=str,
        default="2023-12-31",
        help="Training end date (YYYY-MM-DD format). Default: 2023-12-31",
    )
    parser.add_argument(
        "--test-start",
        type=str,
        default="2024-01-01",
        help="Test start date (YYYY-MM-DD format). Default: 2024-01-01",
    )
    parser.add_argument(
        "--test-end",
        type=str,
        default="2024-12-31",
        help="Test end date (YYYY-MM-DD format). Default: 2024-12-31",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        default=True,
        help="Run validation on test set before generating 2025 forecast (default: True)",
    )
    parser.add_argument(
        "--no-validate",
        dest="validate",
        action="store_false",
        help="Skip validation on test set",
    )
    parser.add_argument(
        "--forecast-start",
        type=str,
        default="2025-01-01",
        help="Forecast start date (YYYY-MM-DD format). Default: 2025-01-01",
    )
    parser.add_argument(
        "--forecast-end",
        type=str,
        default="2025-12-31",
        help="Forecast end date (YYYY-MM-DD format). Default: 2025-12-31",
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Data Loading
# ─────────────────────────────────────────────────────────────────────────────
def load_data(load_path: str, weather_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load and perform initial parsing of load and weather CSVs.

    Returns
    -------
    load_df    : DataFrame with DatetimeIndex, column 'load_mw'
    weather_df : DataFrame with DatetimeIndex, columns ws1_temp...avg_all_ws_temp
    """
    print("─" * 60)
    print("[1/5] Loading data...")

    # --- Load ---
    load_df = pd.read_csv(load_path, parse_dates=["datetime"])
    load_df = load_df.sort_values("datetime").set_index("datetime")
    # Strip timezone if present (load data is already UTC, stored naively)
    if load_df.index.tz is not None:
        load_df.index = load_df.index.tz_localize(None)

    print(f"      Load  : {load_df.shape[0]:,} rows  |  "
          f"{load_df.index.min()} → {load_df.index.max()}")

    # --- Weather ---
    weather_df = pd.read_csv(weather_path, parse_dates=["datetime"])
    weather_df = weather_df.sort_values("datetime").set_index("datetime")
    # Normalize timezone — strip to naive UTC
    if weather_df.index.tz is not None:
        weather_df.index = weather_df.index.tz_localize(None)

    print(f"      Weather: {weather_df.shape[0]:,} rows  |  "
          f"{weather_df.index.min()} → {weather_df.index.max()}")

    return load_df, weather_df


# ─────────────────────────────────────────────────────────────────────────────
# 3. Data Cleaning
# ─────────────────────────────────────────────────────────────────────────────

# Known bad windows in the load data — tuple of (start, end) inclusive
# These are reporting outages / metering failures, not real grid events.
KNOWN_BAD_WINDOWS = [
    ("2024-08-26 06:00:00", "2024-08-27 02:00:00"),  # meter outage — load drops to 8.6k MW
]


def clean_load(load_df: pd.DataFrame) -> pd.DataFrame:
    """
    1. Resample to a complete hourly grid (fills any timestamp gaps).
    2. Null-out and interpolate known bad reporting windows.
    3. Fill any remaining NaNs via time-based linear interpolation.
    4. Sanity-check: flag hours where load < 50,000 MW as suspicious.

    Returns cleaned DataFrame with a complete hourly DatetimeIndex.
    """
    print("\n[2/5] Cleaning load data...")

    # Step 1: Force complete hourly grid
    load_full = load_df.resample("1h").mean()
    n_gaps_before = load_full["load_mw"].isnull().sum()
    if n_gaps_before > 0:
        print(f"      Gaps found before cleaning: {n_gaps_before} hours — interpolating")

    # Step 2: Null out known bad windows
    for start, end in KNOWN_BAD_WINDOWS:
        mask = (load_full.index >= start) & (load_full.index <= end)
        n_bad = mask.sum()
        if n_bad > 0:
            print(f"      Nulling known bad window {start} → {end} ({n_bad} hours)")
            load_full.loc[mask, "load_mw"] = np.nan

    # Step 3: Time-based linear interpolation
    load_full["load_mw"] = load_full["load_mw"].interpolate(method="time")

    # Step 4: Sanity check — flag but don't remove remaining low-load hours
    suspicious = load_full[load_full["load_mw"] < 50_000]
    if len(suspicious) > 0:
        print(f"      WARNING: {len(suspicious)} hours still below 50,000 MW after cleaning:")
        print(suspicious.to_string())
    else:
        print(f"      Clean load range: "
              f"{load_full['load_mw'].min():,.0f} – {load_full['load_mw'].max():,.0f} MW")

    remaining_nulls = load_full["load_mw"].isnull().sum()
    if remaining_nulls > 0:
        raise ValueError(f"FATAL: {remaining_nulls} null load values remain after cleaning.")

    print(f"      Final load rows: {len(load_full):,}")
    return load_full


def clean_weather(weather_df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate weather data completeness. Weather was pre-validated as clean
    but we guard against future data issues.
    """
    print("\n      Checking weather data...")
    null_counts = weather_df.isnull().sum()
    if null_counts.any():
        print(f"      WARNING: Weather nulls found:\n{null_counts[null_counts > 0]}")
        print("      Interpolating via time method...")
        weather_df = weather_df.interpolate(method="time")
    else:
        print(f"      Weather clean — zero nulls across {weather_df.shape[1]} columns")

    return weather_df


# ─────────────────────────────────────────────────────────────────────────────
# 4. Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────

# US federal holidays used for load depression adjustment.
# Format: MM-DD (ignores year — approximate but sufficient for annual model)
HOLIDAY_DATES = [
    "01-01",  # New Year's Day
    "01-15",  # MLK Day (approx 3rd Monday Jan)
    "02-19",  # Presidents' Day (approx 3rd Monday Feb)
    "05-27",  # Memorial Day (approx last Monday May)
    "07-04",  # Independence Day
    "09-02",  # Labor Day (approx 1st Monday Sep)
    "11-28",  # Thanksgiving (approx 4th Thursday Nov)
    "12-25",  # Christmas Day
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the complete feature matrix from a DataFrame that has a DatetimeIndex
    and weather temperature columns.

    Feature groups:
    ─────────────────────────────────────────────────────
    Calendar       : hour, dayofweek, month, weekofyear, is_weekend, is_holiday
    Temperature    : raw avg, per-station, CDH, HDH, squared terms
    Interactions   : hour × CDH, hour × HDH (captures seasonal daily shape)
    Cyclic encoding: sin/cos for hour, day-of-week, month
                     (prevents artificial boundary at 23→0, Sun→Mon, Dec→Jan)
    Season flags   : is_summer, is_winter (for explicit seasonal splitting)
    ─────────────────────────────────────────────────────

    CDH = Cooling Degree Hours (base 65°F) — proxy for AC load
    HDH = Heating Degree Hours (base 65°F) — proxy for heating load
    These two features linearize the U-shaped load-temperature relationship.
    """
    df = df.copy()

    # ── Calendar ──────────────────────────────────────────────────────────────
    df["hour"]       = df.index.hour
    df["dayofweek"]  = df.index.dayofweek          # 0=Mon … 6=Sun
    df["month"]      = df.index.month
    df["weekofyear"] = df.index.isocalendar().week.astype(int)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["is_holiday"] = df.index.strftime("%m-%d").isin(HOLIDAY_DATES).astype(int)

    # ── Temperature-based features ────────────────────────────────────────────
    t = df["avg_all_ws_temp"]
    df["CDH"]     = (t - 65).clip(lower=0)          # cooling demand
    df["HDH"]     = (65 - t).clip(lower=0)          # heating demand
    df["temp_sq"] = t ** 2                           # curvature near the minimum
    df["CDH_sq"]  = df["CDH"] ** 2                  # accelerating AC load at extremes
    df["HDH_sq"]  = df["HDH"] ** 2                  # accelerating heating load at extremes

    # ── Hour × Temperature interactions ──────────────────────────────────────
    # Summer: AC-driven peak builds through the afternoon/evening
    # Winter: heating-driven peak in early morning / evening
    df["hour_x_CDH"] = df["hour"] * df["CDH"]
    df["hour_x_HDH"] = df["hour"] * df["HDH"]

    # ── Season flags ──────────────────────────────────────────────────────────
    df["is_summer"] = df["month"].isin([6, 7, 8]).astype(int)
    df["is_winter"] = df["month"].isin([12, 1, 2]).astype(int)

    # ── Cyclic (sine/cosine) encodings ────────────────────────────────────────
    df["hour_sin"]  = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"]  = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"]   = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"]   = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    return df


def get_feature_columns(weather_df: pd.DataFrame) -> list[str]:
    """Return ordered list of feature column names."""
    ws_cols = [c for c in weather_df.columns if c.startswith("ws")]
    return [
        # Calendar
        "hour", "dayofweek", "month", "weekofyear",
        "is_weekend", "is_holiday",
        # Temperature
        "avg_all_ws_temp", "CDH", "HDH",
        "temp_sq", "CDH_sq", "HDH_sq",
        # Interactions
        "hour_x_CDH", "hour_x_HDH",
        # Season
        "is_summer", "is_winter",
        # Cyclic
        "hour_sin", "hour_cos",
        "dow_sin", "dow_cos",
        "month_sin", "month_cos",
        # Individual weather stations
        *ws_cols,
    ]


# ─────────────────────────────────────────────────────────────────────────────
# 5. Model Training
# ─────────────────────────────────────────────────────────────────────────────
def build_model() -> HistGradientBoostingRegressor:
    """
    HistGradientBoostingRegressor is sklearn's native LightGBM-equivalent.

    Hyperparameter rationale:
      max_iter=500         : Enough boosting rounds; not bottlenecked by compute
      learning_rate=0.05   : Conservative step size; avoids overfitting
      max_leaf_nodes=63    : Equivalent to max_depth≈6; captures nonlinear
                             interactions without excessive variance
      min_samples_leaf=20  : Regularization — prevents fitting noise in small
                             leaf buckets (especially around holiday/extreme temp)
      l2_regularization=0.1: Shrinks leaf values, improves OOS generalization
    """
    return HistGradientBoostingRegressor(
        max_iter=500,
        learning_rate=0.05,
        max_leaf_nodes=63,
        min_samples_leaf=20,
        l2_regularization=0.1,
        random_state=42,
        early_stopping=False,
        verbose=0,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 6. Validation (2024 Holdout)
# ─────────────────────────────────────────────────────────────────────────────
def run_validation(
    df_feat: pd.DataFrame,
    feature_cols: list[str],
    test_start: str,
    test_end: str,
) -> None:
    """
    Train on the specified training period, evaluate on test period.
    Reports MAPE, MAE, RMSE overall and MAPE broken down by month.
    
    Parameters
    ----------
    df_feat      : DataFrame with DatetimeIndex containing 'load_mw' and all features
    feature_cols : List of feature column names
    test_start   : Test period start date (YYYY-MM-DD)
    test_end     : Test period end date (YYYY-MM-DD)
    """
    print(f"\n[3/5] Running validation ({test_start} to {test_end})...")

    test_start_ts = pd.Timestamp(test_start)
    test_end_ts = pd.Timestamp(test_end)

    test_mask = (df_feat.index >= test_start_ts) & (df_feat.index <= test_end_ts)
    train_mask = ~test_mask

    X_train = df_feat.loc[train_mask, feature_cols]
    y_train = df_feat.loc[train_mask, "load_mw"]
    X_test  = df_feat.loc[test_mask, feature_cols]
    y_test  = df_feat.loc[test_mask, "load_mw"]

    if len(X_test) == 0:
        print("      WARNING: No test data found for the specified date range.")
        return

    print(f"      Training samples: {len(X_train):,}")
    print(f"      Test samples    : {len(X_test):,}")

    model_val = build_model()
    model_val.fit(X_train, y_train)
    y_pred = model_val.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mape = np.mean(np.abs((y_test.values - y_pred) / y_test.values)) * 100

    print(f"\n      ┌─────────────────────────────────────────┐")
    print(f"      │  Out-of-Sample Validation Results       │")
    print(f"      ├─────────────────────────────────────────┤")
    print(f"      │  MAPE : {mape:>6.2f}%                        │")
    print(f"      │  MAE  : {mae:>10,.0f} MW                  │")
    print(f"      │  RMSE : {rmse:>10,.0f} MW                  │")
    print(f"      │  Mean : {y_test.mean():>10,.0f} MW  (actual)       │")
    print(f"      └─────────────────────────────────────────┘")

    # Monthly MAPE breakdown
    monthly = pd.DataFrame({
        "actual": y_test.values,
        "pred":   y_pred,
        "month":  pd.DatetimeIndex(df_feat.loc[test_mask].index).month.values,
    })
    monthly["abs_pct_err"] = np.abs(
        (monthly["actual"] - monthly["pred"]) / monthly["actual"]
    ) * 100

    print("\n      Monthly MAPE breakdown:")
    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    for m, name in enumerate(month_names, start=1):
        subset = monthly[monthly["month"] == m]
        if len(subset) == 0:
            continue
        print(f"        {name}: {subset['abs_pct_err'].mean():.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Final Training + 2025 Forecast Generation
# ─────────────────────────────────────────────────────────────────────────────
def train_and_forecast(
    df_feat: pd.DataFrame,
    weather_df: pd.DataFrame,
    feature_cols: list[str],
    train_start: str,
    train_end: str,
    forecast_start: str,
    forecast_end: str,
) -> pd.DataFrame:
    """
    Train model on specified training period, then forecast on specified
    forecast period using actual weather data.

    Open-loop design: no lagged load values used as features.
    All signals are known exogenous variables (calendar + weather).
    
    Parameters
    ----------
    df_feat       : DataFrame with DatetimeIndex containing historical load + features
    weather_df    : DataFrame with weather data (must cover forecast period)
    feature_cols  : List of feature column names
    train_start   : Training start date (YYYY-MM-DD)
    train_end     : Training end date (YYYY-MM-DD)
    forecast_start: Forecast start date (YYYY-MM-DD)
    forecast_end  : Forecast end date (YYYY-MM-DD)
    """
    print("\n[4/5] Training final model and generating forecast...")

    train_start_ts = pd.Timestamp(train_start)
    train_end_ts = pd.Timestamp(train_end)
    forecast_start_ts = pd.Timestamp(forecast_start)
    forecast_end_ts = pd.Timestamp(forecast_end)

    # ── Train on specified period ─────────────────────────────────────────────
    train_mask = (df_feat.index >= train_start_ts) & (df_feat.index <= train_end_ts)
    X_train_full = df_feat.loc[train_mask, feature_cols]
    y_train_full = df_feat.loc[train_mask, "load_mw"]

    if len(X_train_full) == 0:
        raise ValueError(
            f"No training data found for range {train_start} to {train_end}. "
            "Check that your training dates fall within the available data."
        )

    model_final = build_model()
    model_final.fit(X_train_full, y_train_full)
    print(f"      Trained on {len(X_train_full):,} hourly observations "
          f"({train_start} to {train_end})")

    # ── Build forecast feature matrix ─────────────────────────────────────────
    weather_forecast = weather_df[
        (weather_df.index >= forecast_start_ts) & 
        (weather_df.index <= forecast_end_ts)
    ].copy()

    if len(weather_forecast) == 0:
        raise ValueError(
            f"No weather data found for forecast range {forecast_start} to {forecast_end}. "
            "Check that weather data covers this period."
        )

    df_forecast = pd.DataFrame(index=weather_forecast.index).join(weather_forecast)
    df_forecast_feat = build_features(df_forecast)
    X_forecast = df_forecast_feat[feature_cols]

    # ── Forecast ──────────────────────────────────────────────────────────────
    y_forecast_pred = model_final.predict(X_forecast)

    # ── Sanity checks ─────────────────────────────────────────────────────────
    print(f"\n      Forecast Summary ({forecast_start} to {forecast_end}):")
    print(f"        Rows  : {len(y_forecast_pred):,}")
    print(f"        Min   : {y_forecast_pred.min():>12,.1f} MW")
    print(f"        Max   : {y_forecast_pred.max():>12,.1f} MW")
    print(f"        Mean  : {y_forecast_pred.mean():>12,.1f} MW")
    print(f"        Std   : {y_forecast_pred.std():>12,.1f} MW")

    # Monthly means
    forecast_df = pd.DataFrame({
        "datetime": df_forecast_feat.index,
        "load_mw":  np.round(y_forecast_pred, 4),
    })
    forecast_df["month"] = forecast_df["datetime"].dt.month
    print("\n      Monthly mean forecast (MW):")
    month_names = ["Jan","Feb","Mar","Apr","May","Jun",
                   "Jul","Aug","Sep","Oct","Nov","Dec"]
    monthly_means = forecast_df.groupby("month")["load_mw"].mean()
    for m, name in enumerate(month_names, start=1):
        if m in monthly_means.index:
            print(f"        {name}: {monthly_means[m]:>10,.0f}")

    return forecast_df[["datetime", "load_mw"]]


# ─────────────────────────────────────────────────────────────────────────────
# 8. Save Output
# ─────────────────────────────────────────────────────────────────────────────
def save_forecast(forecast_df: pd.DataFrame, output_path: str) -> None:
    """
    Save forecast to CSV with:
      - datetime column in YYYY-MM-DD HH:MM:SS format (UTC, no tz suffix)
      - load_mw column rounded to 4 decimal places
    """
    print(f"\n[5/5] Saving forecast to {output_path}...")

    out = forecast_df.copy()
    out["datetime"] = pd.to_datetime(out["datetime"]).dt.strftime("%Y-%m-%d %H:%M:%S")

    # Final integrity check
    assert len(out) == 8760, f"Expected 8760 rows, got {len(out)}"
    assert out["load_mw"].isnull().sum() == 0, "Null values in forecast output"

    out.to_csv(output_path, index=False)
    print(f"      Saved {len(out):,} rows → {output_path}")
    print(f"\n      First 5 rows:")
    print(out.head(5).to_string(index=False))
    print(f"\n      Last 5 rows:")
    print(out.tail(5).to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# 9. Main Orchestrator
# ─────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    print("\n" + "═" * 60)
    print("   HOURLY LOAD FORECASTING PIPELINE")
    print("═" * 60)
    print(f"   Load data      : {args.load}")
    print(f"   Weather data   : {args.weather}")
    print(f"   Output         : {args.output}")
    print(f"   Train period   : {args.train_start} → {args.train_end}")
    print(f"   Test period    : {args.test_start} → {args.test_end}")
    print(f"   Forecast period: {args.forecast_start} → {args.forecast_end}")
    print(f"   Validate       : {args.validate}")
    print("═" * 60)

    # ── 1. Load ───────────────────────────────────────────────────────────────
    load_df, weather_df = load_data(args.load, args.weather)

    # ── 2. Clean ──────────────────────────────────────────────────────────────
    load_clean   = clean_load(load_df)
    weather_clean = clean_weather(weather_df)

    # ── 3. Merge + Feature Engineering ───────────────────────────────────────
    # Join load with weather on shared index
    df_merged = load_clean.join(weather_clean, how="left")

    if df_merged["avg_all_ws_temp"].isnull().sum() > 0:
        raise ValueError("Weather join produced nulls — check datetime alignment.")

    df_feat = build_features(df_merged)
    feature_cols = get_feature_columns(weather_clean)

    print(f"\n      Features: {len(feature_cols)}")
    print(f"      Feature list: {feature_cols}")

    # ── 4. Validation ─────────────────────────────────────────────────────────
    if args.validate:
        run_validation(df_feat, feature_cols, args.test_start, args.test_end)

    # ── 5. Final Train + Forecast ─────────────────────────────────────────────
    forecast_df = train_and_forecast(
        df_feat,
        weather_clean,
        feature_cols,
        args.train_start,
        args.train_end,
        args.forecast_start,
        args.forecast_end,
    )

    # ── 6. Save ───────────────────────────────────────────────────────────────
    save_forecast(forecast_df, args.output)

    print("\n" + "═" * 60)
    print("   PIPELINE COMPLETE")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    main()