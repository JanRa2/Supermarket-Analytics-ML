
import pandas as pd
import os

print("\n===== FAVORITA DATA QUALITY ANALYSIS =====")

folder = "dataset/favorita"
train_path = os.path.join(folder, "train.csv")

# Process large training file in chunks
chunk_size = 200000

total_rows = 0
missing_counts = None
zero_sales = 0
negative_sales = 0
invalid_dates = 0

min_date = None
max_date = None
min_sales = float("inf")
max_sales = float("-inf")

stores = set()
families = set()

for chunk in pd.read_csv(train_path, chunksize=chunk_size):

    total_rows += len(chunk)

    if missing_counts is None:
        missing_counts = pd.Series(
            0, index=chunk.columns, dtype="int64"
        )

    missing_counts += chunk.isnull().sum()

    chunk["date"] = pd.to_datetime(
        chunk["date"], errors="coerce"
    )

    invalid_dates += chunk["date"].isna().sum()

    chunk_min = chunk["date"].min()
    chunk_max = chunk["date"].max()

    if pd.notna(chunk_min):
        min_date = chunk_min if min_date is None else min(min_date, chunk_min)

    if pd.notna(chunk_max):
        max_date = chunk_max if max_date is None else max(max_date, chunk_max)

    zero_sales += (chunk["sales"] == 0).sum()
    negative_sales += (chunk["sales"] < 0).sum()

    min_sales = min(min_sales, chunk["sales"].min())
    max_sales = max(max_sales, chunk["sales"].max())

    stores.update(chunk["store_nbr"].dropna().unique())
    families.update(chunk["family"].dropna().unique())

print("\n===== TRAINING DATA SUMMARY =====")

print("Total Records:", total_rows)
print("Date Range:", min_date, "to", max_date)
print("Unique Stores:", len(stores))
print("Unique Product Families:", len(families))

print("\nSales Information:")
print("Minimum Sales:", min_sales)
print("Maximum Sales:", max_sales)
print("Zero Sales Records:", zero_sales)
print("Negative Sales Records:", negative_sales)

print("\nMissing Values Across Entire Training Dataset:")
print(missing_counts)

print("\nInvalid Dates:", invalid_dates)

# Inspect smaller supporting files
print("\n===== SUPPORTING FILE VALIDATION =====")

files = [
    "test.csv",
    "stores.csv",
    "transactions.csv",
    "holidays_events.csv",
    "oil.csv",
    "sample_submission.csv"
]

for file in files:

    data = pd.read_csv(os.path.join(folder, file))

    print(f"\n{file}")
    print("Shape:", data.shape)
    print("Missing Values:", data.isnull().sum().sum())
    print("Duplicate Rows:", data.duplicated().sum())

print("\n===== DATA QUALITY ANALYSIS COMPLETED =====")
