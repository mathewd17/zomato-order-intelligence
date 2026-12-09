
import pandas as pd


# Helper function: logs dataset status
def log_cleaning_status(df, step_name, rows_before=None):

    columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather"
    ]

    missing_cells = df[columns].isnull().sum().sum()

    print(f"\n{step_name}")

    if rows_before is not None:
        print(f"Rows before: {rows_before}")
        print(f"Rows after: {len(df)}")
        print(f"Rows removed: {rows_before - len(df)}")
    else:
        print(f"Rows: {len(df)}")

    print(f"Missing cells: {missing_cells}")


# Main cleaning function
def clean_orders(df):


    # Step 1: Remove exact duplicates

    rows_before = len(df)

    df = df.drop_duplicates(keep="first")

    log_cleaning_status(df, "Step 1 - Duplicate removal", rows_before)

    
    # Step 2: Standardize strings

    # Remove leading and trailing whitespace from string columns
    string_columns = df.select_dtypes(include="object").columns

    for column in string_columns:
        df[column] = df[column].str.strip()

    # Standardize city names
    df["city"] = df["city"].str.title()

    # Replace Bangalore with Bengaluru
    df["city"] = df["city"].replace("Bangalore", "Bengaluru")

    # Convert text NA in weather into actual missing values
    df["weather"] = df["weather"].replace("NA", pd.NA)

    log_cleaning_status(df, "Step 2 - String standardization")


    # Step 3A: Correct order_value_inr data type

    df["order_value_inr"] = (
        df["order_value_inr"]
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )

    df["order_value_inr"] = pd.to_numeric(df["order_value_inr"])

    log_cleaning_status(df, "Step 3A - Order value conversion")


    # Step 3B: Correct timestamp data type

    # Parse DD/MM/YYYY HH:MM format
    format_1 = pd.to_datetime(
        df["order_ts"],
        format="%d/%m/%Y %H:%M",
        errors="coerce"
    )

    # Parse YYYY-MM-DD HH:MM format
    format_2 = pd.to_datetime(
        df["order_ts"],
        format="%Y-%m-%d %H:%M",
        errors="coerce"
    )

    # Combine both parsed results
    df["order_ts"] = format_1.fillna(format_2)

    log_cleaning_status(df, "Step 3B - Timestamp conversion")


    # Step 4: Remove impossible records

    rows_before = len(df)

    df = df[
        (df["items"] >= 1) &
        ((df["distance_km"].isna()) | (df["distance_km"] >= 0))
    ].copy()

    log_cleaning_status(df, "Step 4 - Remove impossible records", rows_before)


    return df
