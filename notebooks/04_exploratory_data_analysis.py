import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("dataset/supermarket_cleaned.csv")

# Convert Date column
df["Date"] = pd.to_datetime(df["Date"])

# Set chart style
sns.set_theme(style="whitegrid")

print("\n===== EXPLORATORY DATA ANALYSIS =====")

# 1. Sales by Product Category
category_sales = df.groupby("Product line")["Sales"].sum().sort_values()

plt.figure(figsize=(10, 6))
category_sales.plot(kind="barh")
plt.title("Total Sales by Product Category")
plt.xlabel("Total Sales")
plt.ylabel("Product Category")
plt.tight_layout()
plt.savefig("static/sales_by_category.png")
plt.show()

# 2. Sales by Branch
branch_sales = df.groupby("Branch")["Sales"].sum()

plt.figure(figsize=(8, 5))
branch_sales.plot(kind="bar")
plt.title("Total Sales by Branch")
plt.xlabel("Branch")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.savefig("static/sales_by_branch.png")
plt.show()

# 3. Payment Method Distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Payment")
plt.title("Payment Method Distribution")
plt.xlabel("Payment Method")
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.savefig("static/payment_distribution.png")
plt.show()

# 4. Customer Rating Distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="Rating", bins=10, kde=True)
plt.title("Customer Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("static/customer_ratings.png")
plt.show()

# 5. Daily Sales Trend
daily_sales = df.groupby("Date")["Sales"].sum().sort_index()

plt.figure(figsize=(12, 5))
daily_sales.plot()
plt.title("Daily Sales Trend")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("static/daily_sales_trend.png")
plt.show()

print("\n===== SALES SUMMARY =====")
print("\nSales by Product Category:")
print(category_sales.sort_values(ascending=False))

print("\nSales by Branch:")
print(branch_sales.sort_values(ascending=False))

print("\nAverage Customer Rating:")
print(df["Rating"].mean())

print("\nTotal Sales:")
print(df["Sales"].sum())

print("\nEDA COMPLETED SUCCESSFULLY!")