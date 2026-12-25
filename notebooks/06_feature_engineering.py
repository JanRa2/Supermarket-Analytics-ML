
import pandas as pd

df = pd.read_csv("dataset/supermarket_cleaned.csv")

print("\n===== FEATURE ENGINEERING =====")

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

print("\nFirst 5 Rows:")
print(df.head())

print("\nFEATURE INSPECTION COMPLETED")

print("\n===== DATE AND TIME FORMAT CHECK =====")

print("\nFirst 10 Dates:")
print(df["Date"].head(10).tolist())

print("\nFirst 10 Times:")
print(df["Time"].head(10).tolist())

print("\nUnique Date Examples:")
print(df["Date"].unique()[:10])