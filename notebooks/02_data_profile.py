import pandas as pd

# Load dataset
df = pd.read_csv("dataset/SuperMarket Analysis.csv")

print("\n===== DATASET PROFILE =====")

# Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Check unique values in categorical columns
categorical_columns = [
    "Branch",
    "City",
    "Customer type",
    "Gender",
    "Product line",
    "Payment"
]

print("\n===== CATEGORY ANALYSIS =====")

for column in categorical_columns:
    print(f"\n{column}:")
    print(df[column].value_counts())

# Numerical statistics
print("\n===== NUMERICAL ANALYSIS =====")
print(df.describe())

# Check date and time samples
print("\n===== DATE AND TIME SAMPLES =====")
print(df[["Date", "Time"]].head(10))

print("\n===== ANALYSIS COMPLETED =====")