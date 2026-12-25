import pandas as pd

# Load original dataset
df = pd.read_csv("dataset/SuperMarket Analysis.csv")

# Create a separate working copy
df = df.copy()

print("\n===== DATA CLEANING STARTED =====")

# Remove unnecessary spaces from text columns
text_columns = df.select_dtypes(include=["object", "str"]).columns

for column in text_columns:
    df[column] = df[column].str.strip()

# Convert Date into datetime format
df["Date"] = pd.to_datetime(
    df["Date"],
    format="%m/%d/%Y",
    errors="coerce"
)

# Convert Time into datetime format
df["Time"] = pd.to_datetime(
    df["Time"],
    format="%I:%M:%S %p",
    errors="coerce"
).dt.time

# Check invalid dates and times
print("\nInvalid Dates:", df["Date"].isna().sum())
print("Invalid Times:", df["Time"].isna().sum())

# Check numerical value ranges
print("\n===== VALUE VALIDATION =====")

print("Invalid Quantity:",
      ((df["Quantity"] < 1) | (df["Quantity"] > 10)).sum())

print("Invalid Unit Price:",
      (df["Unit price"] <= 0).sum())

print("Invalid Sales:",
      (df["Sales"] <= 0).sum())

print("Invalid Ratings:",
      ((df["Rating"] < 0) | (df["Rating"] > 10)).sum())

# Check missing values after conversion
print("\n===== MISSING VALUES AFTER CLEANING =====")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv("dataset/supermarket_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")
print("\nFinal Dataset Shape:", df.shape)

print("\n===== DATA CLEANING COMPLETED =====")