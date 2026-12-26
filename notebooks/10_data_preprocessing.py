
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

print("\n===== DATA PREPROCESSING =====")

# Load dataset
df = pd.read_csv("dataset/supermarket_features.csv")

# Select input features and target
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

X = df[features]
y = df["Sales"]

# Separate categorical and numerical columns
categorical_features = [
    "Branch",
    "City",
    "Customer type",
    "Gender",
    "Product line",
    "Day_of_Week",
    "Is_Weekend"
]

numerical_features = [
    "Month",
    "Hour"
]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Create preprocessing transformer
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_features
        )
    ]
)

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data
X_test_processed = preprocessor.transform(X_test)

# Display results
print("\nOriginal Training Shape:", X_train.shape)
print("Original Testing Shape:", X_test.shape)

print("\nProcessed Training Shape:", X_train_processed.shape)
print("Processed Testing Shape:", X_test_processed.shape)

print("\nNumber of Encoded Features:")
print(X_train_processed.shape[1])

print("\n===== PREPROCESSING COMPLETED =====")
