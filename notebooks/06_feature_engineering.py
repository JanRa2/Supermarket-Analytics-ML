
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("dataset/supermarket_cleaned.csv")

print("\n===== FEATURE ENGINEERING =====")

# Convert Date and Time columns
df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d")
df["Time"] = pd.to_datetime(df["Time"], format="%H:%M:%S")

# Extract date features
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["Day_of_Week"] = df["Date"].dt.day_name()

# Extract time features
df["Hour"] = df["Time"].dt.hour

# Identify weekend transactions
df["Is_Weekend"] = df["Date"].dt.day_of_week >= 5

# Display new features
print("\nNew Features Created:")

print(df[[
    "Date",
    "Time",
    "Year",
    "Month",
    "Day",
    "Day_of_Week",
    "Hour",
    "Is_Weekend"
]].head(10))

# Check dataset shape
print("\nUpdated Dataset Shape:")
print(df.shape)

# Save feature-engineered dataset
df.to_csv("dataset/supermarket_features.csv", index=False)

print("\nFeature-engineered dataset saved successfully!")

print("\n===== FEATURE ENGINEERING COMPLETED =====")
