
import pandas as pd
from pathlib import Path

DATA_DIR = Path("dataset/favorita")

print("\n===== TRANSACTION INVESTIGATION =====")

df = pd.read_csv(
    DATA_DIR / "favorita_train_merged.csv.gz",
    parse_dates=["date"],
    low_memory=False
)

# Group product-family records into store-date totals
daily = (
    df.groupby(["date", "store_nbr", "transactions_missing"],
               observed=True)
    .agg(
        daily_sales=("sales", "sum"),
        product_families=("family", "nunique"),
        nonzero_sales_families=("sales", lambda x: (x > 0).sum())
    )
    .reset_index()
)

# 1. Compare missing and available transaction records
print("\n===== SALES COMPARISON =====")

print(
    daily.groupby("transactions_missing")
    .agg(
        store_days=("store_nbr", "size"),
        average_sales=("daily_sales", "mean"),
        total_sales=("daily_sales", "sum"),
        zero_sales_days=("daily_sales", lambda x: (x == 0).sum()),
        nonzero_sales_days=("daily_sales", lambda x: (x > 0).sum())
    )
)

# 2. Inspect missing transaction days with sales
print("\n===== MISSING TRANSACTION DAYS WITH SALES =====")

missing_days = daily[daily["transactions_missing"]]

print("Total missing store-days:", len(missing_days))
print("Missing store-days with sales > 0:",
      (missing_days["daily_sales"] > 0).sum())
print("Missing store-days with zero sales:",
      (missing_days["daily_sales"] == 0).sum())

print("\nFirst 15 missing store-days:")
print(missing_days.head(15).to_string(index=False))

# 3. Check missing transaction days by store
print("\n===== MISSING TRANSACTIONS BY STORE =====")

print(
    missing_days.groupby("store_nbr")
    .size()
    .sort_values(ascending=False)
    .head(15)
)

# 4. Check whether all product families are represented
print("\n===== PRODUCT FAMILY COVERAGE =====")

print(daily["product_families"].value_counts().sort_index())

print("\n===== INVESTIGATION COMPLETED =====")
