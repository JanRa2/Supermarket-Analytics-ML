
import pandas as pd
from pathlib import Path

# Dataset folder
DATA_DIR = Path("dataset/favorita")

print("\n===== FAVORITA SUPPORTING DATA CHECK =====")

# 1. STORES DATA
print("\n===== STORES DATA =====")
stores = pd.read_csv(DATA_DIR / "stores.csv")

print("Shape:", stores.shape)
print("Columns:", stores.columns.tolist())
print("\nFirst 5 rows:")
print(stores.head())

# 2. TRANSACTIONS DATA
print("\n===== TRANSACTIONS DATA =====")
transactions = pd.read_csv(DATA_DIR / "transactions.csv")

transactions["date"] = pd.to_datetime(transactions["date"])

print("Shape:", transactions.shape)
print("Columns:", transactions.columns.tolist())
print("Date Range:", transactions["date"].min(), "to", transactions["date"].max())
print("\nFirst 5 rows:")
print(transactions.head())

# 3. HOLIDAYS AND EVENTS DATA
print("\n===== HOLIDAYS AND EVENTS DATA =====")
holidays = pd.read_csv(DATA_DIR / "holidays_events.csv")

print("Shape:", holidays.shape)
print("Columns:", holidays.columns.tolist())
print("\nHoliday Types:")
print(holidays["type"].value_counts())

print("\nHoliday Locales:")
print(holidays["locale"].value_counts())

print("\nTransferred Holiday Counts:")
print(holidays["transferred"].value_counts())

print("\nFirst 5 rows:")
print(holidays.head())

# 4. OIL DATA
print("\n===== OIL DATA =====")
oil = pd.read_csv(DATA_DIR / "oil.csv")

oil["date"] = pd.to_datetime(oil["date"])

print("Shape:", oil.shape)
print("Columns:", oil.columns.tolist())
print("Missing Values:")
print(oil.isnull().sum())

print("\nDate Range:", oil["date"].min(), "to", oil["date"].max())
print("\nFirst 5 rows:")
print(oil.head())

# 5. TEST DATA
print("\n===== TEST DATA =====")
test = pd.read_csv(DATA_DIR / "test.csv")

test["date"] = pd.to_datetime(test["date"])

print("Shape:", test.shape)
print("Columns:", test.columns.tolist())
print("Date Range:", test["date"].min(), "to", test["date"].max())
print("\nFirst 5 rows:")
print(test.head())

# 6. PROMOTION DISTRIBUTION IN TRAIN DATA
print("\n===== PROMOTION DISTRIBUTION =====")

promotion = pd.read_csv(
    DATA_DIR / "train.csv",
    usecols=["onpromotion"]
)

print(promotion["onpromotion"].value_counts().head(10))

print("\nPromotion Summary:")
print(promotion["onpromotion"].describe())

print("\n===== SUPPORTING DATA CHECK COMPLETED =====")
