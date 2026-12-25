import pandas as pd

df = pd.read_csv("dataset/supermarket_cleaned.csv")

print("\n===== BRANCH VALIDATION =====")

print("\nBranch transaction counts:")
print(df["Branch"].value_counts(dropna=False))

print("\nSales missing values:")
print(df["Sales"].isna().sum())

print("\nSales data type:")
print(df["Sales"].dtype)

print("\nSales by each branch:")
print(
    df.groupby("Branch", dropna=False)["Sales"]
    .agg(["count", "sum"])
)

print("\nTotal sales:")
print(df["Sales"].sum())

print("\n===== CHART FILE CHECK =====")

import os

for file in [
    "sales_by_category.png",
    "sales_by_branch.png",
    "payment_distribution.png",
    "customer_ratings.png",
    "daily_sales_trend.png"
]:
    path = os.path.join("static", file)
    print(file, "Exists:", os.path.exists(path))

print("\nVALIDATION COMPLETED")