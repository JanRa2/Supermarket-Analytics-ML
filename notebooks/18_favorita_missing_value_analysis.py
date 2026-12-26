
import pandas as pd
from pathlib import Path

DATA_DIR = Path("dataset/favorita")

print("\n===== FAVORITA MISSING VALUE ANALYSIS =====")

# Load integrated dataset
df = pd.read_csv(
    DATA_DIR / "favorita_train_merged.csv.gz",
    parse_dates=["date"]
)

# 1. Transaction missing-value analysis
print("\n===== TRANSACTION ANALYSIS =====")

print("Missing transaction records:")
print(df["transactions_missing"].value_counts())

print("\nMissing transaction percentage:")
print(round(df["transactions_missing"].mean() * 100, 2), "%")

# Count unique store-date combinations
missing_transaction_days = (
    df.loc[df["transactions_missing"], ["date", "store_nbr"]]
    .drop_duplicates()
)

print(
    "\nUnique store-date combinations with missing transactions:",
    len(missing_transaction_days)
)

print("\nSales comparison:")
print(
    df.groupby("transactions_missing")["sales"]
    .agg(["count", "mean", "sum"])
)

# 2. Oil price analysis
print("\n===== OIL PRICE ANALYSIS =====")

print("Missing oil records:")
print(df["oil_missing"].value_counts())

print("\nMissing oil percentage:")
print(round(df["oil_missing"].mean() * 100, 2), "%")

missing_oil_dates = (
    df.loc[df["oil_missing"], "date"]
    .drop_duplicates()
    .sort_values()
)

print("\nNumber of unique dates with missing oil prices:")
print(len(missing_oil_dates))

print("\nFirst 15 dates with missing oil prices:")
print(missing_oil_dates.head(15).to_list())

# 3. Check missing oil dates by weekday
print("\n===== OIL MISSING BY WEEKDAY =====")

oil_weekdays = df.loc[
    df["oil_missing"], ["date"]
].drop_duplicates().copy()

oil_weekdays["weekday"] = oil_weekdays["date"].dt.day_name()

print(oil_weekdays["weekday"].value_counts())

# 4. Final summary
print("\n===== FINAL SUMMARY =====")

print("Total records:", len(df))
print("Total stores:", df["store_nbr"].nunique())
print("Total product families:", df["family"].nunique())
print("Date range:", df["date"].min(), "to", df["date"].max())

print("\n===== MISSING VALUE ANALYSIS COMPLETED =====")
