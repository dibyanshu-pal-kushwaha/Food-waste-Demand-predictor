import pandas as pd

DATA_PATH = "data/food_waste.csv"

df = pd.read_csv(DATA_PATH)

print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
print("\n--- Exact Column Names & Types ---")
for col in df.columns:
    print(f"  {col}: {df[col].dtype} (nulls: {df[col].isnull().sum()})")

print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Numeric Summary ---")
print(df.describe())