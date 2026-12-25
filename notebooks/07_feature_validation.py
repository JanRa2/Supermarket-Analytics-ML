
import pandas as pd
import os

file_path = "dataset/supermarket_features.csv"

print("\n===== FEATURE VALIDATION =====")

# Check whether file exists
print("\nFile Exists:", os.path.exists(file_path))

# Load feature-engineered dataset
df = pd.read_csv(file_path)

# Check dataset shape
print("\nDataset Shape:")
print(df.shape)

# Check all columns
print("\nColumn Names:")
print(df.columns.tolist())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check newly created features
new_features = [
    "Year",
    "Month",
    "Day",
    "Day_of_Week",
    "Hour",
    "Is_Weekend"
]

print("\nNew Feature Summary:")
print(df[new_features].head(10))

# Check duplicate records
print("\nDuplicate Rows:", df.duplicated().sum())

print("\n===== VALIDATION COMPLETED =====")
