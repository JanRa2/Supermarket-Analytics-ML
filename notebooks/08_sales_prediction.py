
import pandas as pd

# Load feature-engineered dataset
df = pd.read_csv("dataset/supermarket_features.csv")

print("\n===== SALES PREDICTION MODEL =====")

# Select input features
features = [
    "Branch",
    "City",
    "Customer type",
    "Gender",
    "Product line",
    "Month",
    "Day_of_Week",
    "Hour",
    "Is_Weekend"
]

# Select target column
target = "Sales"

X = df[features]
y = df[target]

# Display input and target information
print("\nInput Features (X):")
print(X.head())

print("\nTarget Variable (y):")
print(y.head())

# Check dataset dimensions
print("\nInput Shape:", X.shape)
print("Target Shape:", y.shape)

# Check missing values
print("\nMissing Values in X:")
print(X.isnull().sum().sum())

print("\nMissing Values in y:")
print(y.isnull().sum())

# Sales statistics
print("\nSales Statistics:")
print(y.describe())

print("\n===== DATA SELECTION COMPLETED =====")
