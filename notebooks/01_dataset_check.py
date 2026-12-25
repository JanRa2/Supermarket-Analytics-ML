import pandas as pd

# Load the supermarket dataset
file_path = "dataset/SuperMarket Analysis.csv"

df = pd.read_csv(file_path)

# Display basic dataset information
print("\n--- SUPERMARKET DATASET ---")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())