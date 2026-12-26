
import pandas as pd
from pathlib import Path

DATA_DIR = Path("dataset/favorita")

print("\n===== TRANSACTION EXCEPTION INVESTIGATION =====")

# Load integrated data
df = pd.read_csv(
    DATA_DIR / "favorita_train_merged.csv.gz",
    parse_dates=["date"],
    low_memory=False
)

# Create one record per store per day
daily = (
    df.groupby(["date", "store_nbr"], observed=True)
    .agg(
        daily_sales=("sales", "sum"),
        transactions=("transactions", "first"),
        transactions_missing=("transactions_missing", "first")
    )
    .reset_index()
)

daily = daily.sort_values(["store_nbr", "date"])

# Previous and next day information for each store
grouped = daily.groupby("store_nbr")

daily["previous_day_sales"] = grouped["daily_sales"].shift(1)
daily["next_day_sales"] = grouped["daily_sales"].shift(-1)

daily["previous_day_transactions"] = grouped["transactions"].shift(1)
daily["next_day_transactions"] = grouped["transactions"].shift(-1)

daily["previous_day_date"] = grouped["date"].shift(1)
daily["next_day_date"] = grouped["date"].shift(-1)

# Select missing transaction days with positive sales
exceptions = daily[
    daily["transactions_missing"] & (daily["daily_sales"] > 0)
].copy()

# Verify adjacent records are from consecutive calendar days
exceptions["previous_day_consecutive"] = (
    exceptions["date"] - exceptions["previous_day_date"]
).dt.days == 1

exceptions["next_day_consecutive"] = (
    exceptions["next_day_date"] - exceptions["date"]
).dt.days == 1

# Add store details
stores = pd.read_csv(DATA_DIR / "stores.csv")

exceptions = exceptions.merge(
    stores,
    on="store_nbr",
    how="left",
    validate="many_to_one"
)

print("\n===== EXCEPTION SUMMARY =====")
print("Total exceptional store-days:", len(exceptions))
print("Total sales on these days:", exceptions["daily_sales"].sum())
print("Average sales:", exceptions["daily_sales"].mean())

print("\n===== EXCEPTIONS BY STORE =====")
print(
    exceptions.groupby(["store_nbr", "city", "state"])
    .agg(
        exception_days=("date", "count"),
        total_sales=("daily_sales", "sum")
    )
    .sort_values("exception_days", ascending=False)
)

print("\n===== ALL EXCEPTIONAL STORE-DAYS =====")

columns = [
    "date",
    "store_nbr",
    "city",
    "state",
    "daily_sales",
    "previous_day_sales",
    "next_day_sales",
    "previous_day_transactions",
    "next_day_transactions",
    "previous_day_consecutive",
    "next_day_consecutive"
]

print(exceptions[columns].to_string(index=False))

# Save report
output_path = DATA_DIR / "transaction_exceptions.csv"
exceptions[columns].to_csv(output_path, index=False)

print("\nReport saved to:", output_path)
print("\n===== EXCEPTION INVESTIGATION COMPLETED =====")
