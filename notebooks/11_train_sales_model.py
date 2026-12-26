
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("\n===== SALES PREDICTION MODEL TRAINING =====")

# Load dataset
df = pd.read_csv("dataset/supermarket_features.csv")

# Select input features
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

features = categorical_features + numerical_features

X = df[features]
y = df["Sales"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)

# Create Random Forest model pipeline
rf_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                random_state=42
            )
        )
    ]
)

# Train model
print("\nTraining Random Forest model...")

rf_model.fit(X_train, y_train)

print("Model training completed!")

# Make predictions
y_pred = rf_model.predict(X_test)

# Baseline model for comparison
baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)
baseline_pred = baseline.predict(X_test)

# Evaluation function
def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    print(f"\n{name}")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))


# Evaluate both models
evaluate_model(
    "BASELINE MODEL",
    y_test,
    baseline_pred
)

evaluate_model(
    "RANDOM FOREST MODEL",
    y_test,
    y_pred
)

print("\n===== MODEL TRAINING COMPLETED =====")
