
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


# Outlier function

def flag_outliers(train, test):

    # calculate quartiles using training data only
    Q1 = train["order_value_inr"].quantile(0.25)
    Q3 = train["order_value_inr"].quantile(0.75)

    # calculate IQR
    IQR = Q3 - Q1

    # define outlier boundries
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    print(f"\nQ1: {Q1:.2f}")
    print(f"Q3: {Q3:.2f}")
    print(f"IQR: {IQR:.2f}")
    print("Outlier boundries:")
    print(f"Lower bound: {lower_bound:.2f}")
    print(f"Upper bound: {upper_bound:.2f}")

    # flag outliers in training datasets
    train = train.copy()
    train["is_value_outlier"] = (
        (train["order_value_inr"] < lower_bound) |
        (train["order_value_inr"] > upper_bound) 
    ).astype(int)

    # Flag outliers in testing data using training boundaries
    test = test.copy()
    test["is_value_outlier"] = (
        (test["order_value_inr"] < lower_bound) |
        (test["order_value_inr"] > upper_bound)
    ).astype(int)

    print("\nOutlier counts:")
    print("Training:", train["is_value_outlier"].sum())
    print("Testing:", test["is_value_outlier"].sum())

    return train, test


# Impute function for missing values

def impute_train_test(train, test):

    train = train.copy()
    test = test.copy()

    # Numerical columns: calculate median from training data
    numeric_column = ["distance_km", "prep_time_min", "rider_load"]

    for column in numeric_column:

        median_value = train[column].median()

        train[column] = train[column].fillna(median_value)
        test[column] = test[column].fillna(median_value)

        print(f"{column} median: {median_value:.2f}")

    # Categorical columns: calculate mode from training data
    weather_mode = train["weather"].mode()[0]

    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)

    print(f"Weather mode: {weather_mode}")

    return train, test
