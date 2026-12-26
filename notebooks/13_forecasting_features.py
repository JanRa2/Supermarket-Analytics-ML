
import pandas as pd

print("\n===== FORECASTING FEATURE ENGINEERING =====")

# Load daily sales dataset
df = pd.read_csv("dataset/daily_category_sales.csv")

df["Date"] = pd.to_datetime(df["Date"])

# Sort by category and date
df = df.sort_values(
    ["Product line", "Date"]
).reset_index(drop=True)

# Create historical sales features separately for each category
grouped = df.groupby("Product line")["Sales"]

df["Previous_Day_Sales"] = grouped.shift(1)

df["Previous_7_Day_Sales"] = grouped.shift(7)

df["Previous_14_Day_Sales"] = grouped.shift(14)

# Rolling averages using only previous days
df["Average_7_Day_Sales"] = (
    df.groupby("Product line")["Sales"]
    .transform(
        lambda x: x.shift(1).rolling(7).mean()
    )
)

df["Average_14_Day_Sales"] = (
    df.groupby("Product line")["Sales"]
    .transform(
        lambda x: x.shift(1).rolling(14).mean()
    )
)

# Save the feature-engineered dataset
df.to_csv(
    "dataset/forecasting_features.csv",
    index=False
)

print("\nForecasting features created!")

print("\nDataset Shape:", df.shape)

print("\nNew Columns:")
print([
    "Previous_Day_Sales",
    "Previous_7_Day_Sales",
    "Previous_14_Day_Sales",
    "Average_7_Day_Sales",
    "Average_14_Day_Sales"
])

print("\nMissing Values:")
print(df.isnull().sum())

print("\nSample Data:")
print(df.tail(10))

print("\nSaved: dataset/forecasting_features.csv")

print("\n===== COMPLETED =====")
