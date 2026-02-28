import argparse
import os
import re
import sys
import pandas as pd

EXPECTED_COLUMNS = ["datetime", "forecast_load"]
EXPECTED_ROWS = 8760


# ----------------------------
# 1️⃣ File Name Validation
# ----------------------------
def validate_filename(filepath):
    base_name = os.path.basename(filepath)

    pattern = r"^[A-Za-z0-9]+_round[0-9]+_\d{8}\.csv$"

    if not re.match(pattern, base_name):
        print("❌ Invalid file name format.")
        print("Expected: TeamName_roundX_YYYYMMDD.csv")
        print("Example: AlphaForecasters_round1_20260212.csv")
        return False

    print("✅ File name format is valid.")
    return True


# ----------------------------
# 2️⃣ Column Validation
# ----------------------------
def validate_columns(df):
    if list(df.columns) != EXPECTED_COLUMNS:
        print("❌ Invalid columns.")
        print(f"Expected columns exactly: {EXPECTED_COLUMNS}")
        print(f"Found columns: {list(df.columns)}")
        return False

    print("✅ Column structure is valid.")
    return True


# ----------------------------
# 3️⃣ Row Count Validation
# ----------------------------
def validate_row_count(df):
    if len(df) != EXPECTED_ROWS:
        print(f"❌ Invalid number of rows. Expected {EXPECTED_ROWS}, found {len(df)}.")
        return False

    print("✅ Row count is valid (8760 rows).")
    return True


# ----------------------------
# 4️⃣ Datetime Validation (ROBUST)
# ----------------------------
def validate_datetime(df):

    if df["datetime"].isnull().any():
        print("❌ Missing datetime values detected.")
        return False

    try:
        parsed_dt = pd.to_datetime(
            df["datetime"],
            format="%Y-%m-%d %H:%M:%S",
            errors="raise"
        )
    except ValueError:
        print("❌ Datetime format invalid. Expected format: yyyy-mm-dd hh:mm:ss")
        return False

    # Ensure timezone-unaware
    if parsed_dt.dt.tz is not None:
        print("❌ Datetime must be timezone-unaware (UTC).")
        return False

    # Detect duplicates
    if parsed_dt.duplicated().any():
        dupes = parsed_dt[parsed_dt.duplicated()]
        print("❌ Duplicate datetime values detected.")
        print("Sample duplicates:")
        print(dupes.head())
        return False

    # Sort to avoid order issues
    parsed_dt = parsed_dt.sort_values().reset_index(drop=True)

    # Check strict hourly difference
    diffs = parsed_dt.diff().dropna()

    invalid_intervals = diffs[diffs != pd.Timedelta(hours=1)]

    if not invalid_intervals.empty:
        print("❌ Datetime values are not strictly hourly continuous.")
        print(f"Found {len(invalid_intervals)} problematic intervals.")

        # Show first few issues
        print("\nSample problematic timestamps:")
        for idx in invalid_intervals.index[:5]:
            print(f"Previous: {parsed_dt[idx-1]}")
            print(f"Current : {parsed_dt[idx]}")
            print(f"Gap     : {invalid_intervals.loc[idx]}")
            print("-----")

        # Detect missing timestamps explicitly
        expected_range = pd.date_range(
            start=parsed_dt.iloc[0],
            periods=EXPECTED_ROWS,
            freq="h"
        )

        missing = expected_range.difference(parsed_dt)

        if len(missing) > 0:
            print("\nMissing timestamps (first 5 shown):")
            print(missing[:5])

        return False

    print("✅ Datetime column is valid.")
    return True


# ----------------------------
# 5️⃣ Forecast Load Validation
# ----------------------------
def validate_forecast_load(df):

    if df["forecast_load"].isnull().any():
        print("❌ Missing forecast_load values detected.")
        return False

    try:
        df["forecast_load"] = pd.to_numeric(df["forecast_load"], errors="raise")
    except ValueError:
        print("❌ forecast_load contains non-numeric values.")
        return False

    print("✅ forecast_load column is valid.")
    return True


# ----------------------------
# MAIN
# ----------------------------
def main():
    parser = argparse.ArgumentParser(description="Validate submission file.")
    parser.add_argument("--file", required=True, help="Path to submission CSV file")

    args = parser.parse_args()
    file_path = args.file

    if not os.path.exists(file_path):
        print("❌ File does not exist.")
        sys.exit(1)

    print("\n🔍 Validating submission...\n")

    all_valid = True

    if not validate_filename(file_path):
        all_valid = False

    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"❌ Failed to read CSV file: {e}")
        sys.exit(1)

    if not validate_columns(df):
        all_valid = False

    if not validate_row_count(df):
        all_valid = False

    if not validate_datetime(df):
        all_valid = False

    if not validate_forecast_load(df):
        all_valid = False

    print("\n------------------------------------")

    if all_valid:
        print("🎉 Submission is VALID and meets all requirements.")
        sys.exit(0)
    else:
        print("❌ Submission is INVALID. Please fix the errors above.")
        sys.exit(1)


if __name__ == "__main__":
    main()