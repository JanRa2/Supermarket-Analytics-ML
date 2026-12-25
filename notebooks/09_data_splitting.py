
import pandas as pd
from sklearn.model_selection import train_test_split

print("\n===== DATA SPLITTING =====")

# Load dataset
df = pd.read_csv("dataset/supermarket_features.csv")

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

# Select target
X = df[features]
y = df["Sales"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Display results
print("\nOriginal Dataset:", df.shape)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

print("\nTraining Target Shape:")
print(y_train.shape)

print("\nTesting Target Shape:")
print(y_test.shape)

print("\n===== DATA SPLITTING COMPLETED =====")
