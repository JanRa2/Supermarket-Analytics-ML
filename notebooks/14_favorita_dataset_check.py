
import os
import pandas as pd

print("\n===== FAVORITA DATASET VALIDATION =====")

folder = "dataset/favorita"

required_files = [
    "train.csv",
    "test.csv",
    "stores.csv",
    "transactions.csv",
    "holidays_events.csv",
    "oil.csv",
    "sample_submission.csv"
]

print("\n===== FILE VALIDATION =====")

for file in required_files:
    path = os.path.join(folder, file)

    if os.path.exists(path):
        print(f"{file}: FOUND")
    else:
        print(f"{file}: MISSING")

# Inspect training dataset
train_path = os.path.join(folder, "train.csv")

if os.path.exists(train_path):

    print("\n===== TRAINING DATASET =====")

    df = pd.read_csv(train_path, nrows=10)

    print("\nFirst 10 Rows:")
    print(df)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values in First 10 Rows:")
    print(df.isnull().sum())

    print("\n===== OTHER FILE SHAPES =====")

    for file in required_files:
        path = os.path.join(folder, file)

        if os.path.exists(path):
            data = pd.read_csv(path)
            print(f"{file}: {data.shape}")

else:
    print("\nTraining file not found. Check the folder location.")

print("\n===== VALIDATION COMPLETED =====")
