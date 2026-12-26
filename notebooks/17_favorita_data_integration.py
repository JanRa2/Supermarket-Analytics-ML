
import pandas as pd
from pathlib import Path

DATA_DIR = Path("dataset/favorita")

print("\n===== FAVORITA DATA INTEGRATION =====")

# 1. Load datasets with memory-friendly data types
print("\nLoading datasets...")

train = pd.read_csv(
    DATA_DIR / "train.csv",
    dtype={
        "store_nbr": "int8",
        "family": "category",
        "sales": "float32",
        "onpromotion": "int16"
    },
    parse_dates=["date"]
)

stores = pd.read_csv(
    DATA_DIR / "stores.csv",
    dtype={"store_nbr": "int8", "cluster": "int8"}
)

transactions = pd.read_csv(
    DATA_DIR / "transactions.csv",
    dtype={"store_nbr": "int8", "transactions": "int32"},
    parse_dates=["date"]
)

oil = pd.read_csv(
    DATA_DIR / "oil.csv",
    dtype={"dcoilwtico": "float32"},
    parse_dates=["date"]
)

holidays = pd.read_csv(
    DATA_DIR / "holidays_events.csv",
    parse_dates=["date"]
)

print("All datasets loaded.")

# 2. Prepare holiday information for each store
print("\nPreparing store-specific holiday information...")

national = holidays[holidays["locale"] == "National"].merge(
    stores[["store_nbr"]], how="cross"
)

regional = holidays[holidays["locale"] == "Regional"].merge(
    stores,
    left_on="locale_name",
    right_on="state"
)

local = holidays[holidays["locale"] == "Local"].merge(
    stores,
    left_on="locale_name",
    right_on="city"
)

store_holidays = pd.concat(
    [national, regional, local],
    ignore_index=True
)

holiday_features = (
    store_holidays
    .groupby(["date", "store_nbr"])
    .agg(
        is_holiday=("type", lambda x: (x == "Holiday").any()),
        is_event=("type", lambda x: (x == "Event").any()),
        holiday_count=("type", "size"),
        is_transferred=("transferred", "max")
    )
    .reset_index()
)

print("Holiday features prepared.")

# 3. Merge store information
print("\nMerging store information...")

df = train.merge(
    stores,
    on="store_nbr",
    how="left",
    validate="many_to_one"
)

# 4. Merge transaction information
print("Merging transaction information...")

df = df.merge(
    transactions,
    on=["date", "store_nbr"],
    how="left",
    validate="many_to_one"
)

# 5. Merge oil prices
print("Merging oil price information...")

df = df.merge(
    oil,
    on="date",
    how="left",
    validate="many_to_one"
)

# 6. Merge holiday information
print("Merging holiday information...")

df = df.merge(
    holiday_features,
    on=["date", "store_nbr"],
    how="left",
    validate="many_to_one"
)

# 7. Create missing-value indicators
df["transactions_missing"] = df["transactions"].isna()
df["oil_missing"] = df["dcoilwtico"].isna()

# No matching holiday means no recorded holiday for that store/date
holiday_columns = [
    "is_holiday",
    "is_event",
    "holiday_count",
    "is_transferred"
]

df[holiday_columns] = df[holiday_columns].fillna(0)

# 8. Validate results
print("\n===== INTEGRATION VALIDATION =====")

print("Original training shape:", train.shape)
print("Integrated dataset shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nNew columns:")
print(df.columns.tolist())

# 9. Save compressed integrated dataset
output_path = DATA_DIR / "favorita_train_merged.csv.gz"

df.to_csv(output_path, index=False, compression="gzip")

print("\nIntegrated dataset saved to:", output_path)
print("\n===== DATA INTEGRATION COMPLETED =====")
