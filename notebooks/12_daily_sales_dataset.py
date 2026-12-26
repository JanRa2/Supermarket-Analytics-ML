
import pandas as pd

print("\n===== DAILY SALES DATASET CREATION =====")

# Load the feature-engineered dataset
df = pd.read_csv("dataset/supermarket_features.csv")

# Convert Date into datetime format
df["Date"] = pd.to_datetime(df["Date"])

# Aggregate transaction data by date and product category
daily_sales = (
    df.groupby(["Date", "Product line"])
    .agg(
        Sales=("Sales", "sum"),
        Quantity=("Quantity", "sum"),
        Transactions=("Invoice ID", "count")
    )
    .reset_index()
)

# Create all date and product-category combinations
all_dates = pd.date_range(
    start=df["Date"].min(),
    end=df["Date"].max(),
    freq="D"
)

all_categories = df["Product line"].unique()

complete_index = pd.MultiIndex.from_product(
    [all_dates, all_categories],
    names=["Date", "Product line"]
)

daily_sales = (
    daily_sales
    .set_index(["Date", "Product line"])
    .reindex(complete_index, fill_value=0)
    .reset_index()
)

# Add calendar features
daily_sales["Day"] = daily_sales["Date"].dt.day
daily_sales["Month"] = daily_sales["Date"].dt.month
daily_sales["Day_of_Week"] = (
    daily_sales["Date"].dt.day_name()
)

# Sort the dataset
daily_sales = daily_sales.sort_values(
    ["Product line", "Date"]
)

# Save the new dataset
daily_sales.to_csv(
    "dataset/daily_category_sales.csv",
    index=False
)

print("\nDataset created successfully!")

print("\nDataset Shape:", daily_sales.shape)

print("\nFirst 10 Rows:")
print(daily_sales.head(10))

print("\nMissing Values:")
print(daily_sales.isnull().sum())

print("\nSaved: dataset/daily_category_sales.csv")

print("\n===== COMPLETED =====")
