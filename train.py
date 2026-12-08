
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = "data/food_waste.csv"
MODEL_PATH = "models/food_waste_model.joblib"

TARGET_COL = "Waste_Quantity"

NUMERIC_FEATURES = [
    "Purchase_Quantity",
    "Daily_Demand",
    "Shelf_Life_Days",
    "Storage_Temperature",
]

CATEGORICAL_FEATURES = [
    "Business_Type",
    "Food_Category",
    "Promotion",
    "Weather",
]


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates()

    # Drop rows where the target value is missing or negative
    df = df.dropna(subset=[TARGET_COL])
    df = df[df[TARGET_COL] >= 0]

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL]

    # 80% training, 20% testing on unseen rows
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    model_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression()),
    ])

    print("Training model...")
    model_pipeline.fit(X_train, y_train)

    predictions = model_pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"Evaluation on {len(X_test)} test rows:")
    print(f"  Mean Absolute Error (MAE): {mae:.2f} kg")
    print(f"  R2 Score: {r2:.3f}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model_pipeline, MODEL_PATH)
    print(f"Saved trained pipeline to {MODEL_PATH}")


if __name__ == "__main__":
    main()
