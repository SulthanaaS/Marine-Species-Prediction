import joblib
import pandas as pd
import numpy as np
from pathlib import Path
# Initialize feature engineering
from src.preprocessing.feature_engineering import FeatureEngineering
from src.models.random_forest_model import RandomForestModel
from src.models.xgboost_model import XGBoostModel

feature_engineering = FeatureEngineering()

# ----------------------------------------
# INPUT VALIDATION SETTINGS
# ----------------------------------------

VALID_DISTRICTS = [
    "Alappuzha",
    "Ernakulam",
    "Kannur",
    "Kasaragod",
    "Kollam",
    "Kozhikode",
    "Malappuram",
    "Thiruvananthapuram",
    "Thrissur"
]

ENVIRONMENTAL_COLUMNS = [
    "chl", "fe", "no3", "nppv", "o2", "ph",
    "phyc", "po4", "si", "so", "thetao", "uo", "vo"
]

REQUIRED_INPUT_COLUMNS = [
    "year",
    "month",
    "district"
] + ENVIRONMENTAL_COLUMNS


def validate_input(input_data):

    # Check whether all required fields are present
    missing_columns = [
        col for col in REQUIRED_INPUT_COLUMNS
        if col not in input_data
    ]

    if missing_columns:
        raise ValueError(
            f"Missing input fields: {missing_columns}"
        )

    # Check for missing or empty values
    for col in REQUIRED_INPUT_COLUMNS:

        if pd.isna(input_data[col]):
            raise ValueError(
                f"Missing value detected in: {col}"
            )

    # Validate month
    month = input_data["month"]

    if not isinstance(month, (int, np.integer)) or not 1 <= month <= 12:
        raise ValueError("Month must be an integer between 1 and 12.")

    # Validate year
    year = input_data["year"]

    if not isinstance(year, (int, np.integer)) or year <= 0:
        raise ValueError("Year must be a positive integer.")

    # Validate district
    district = input_data["district"]

    if district not in VALID_DISTRICTS:
        raise ValueError(
            f"Invalid district: {district}. "
            f"Allowed districts: {VALID_DISTRICTS}"
        )

    # Validate environmental parameters
    for col in ENVIRONMENTAL_COLUMNS:

        try:
            value = float(input_data[col])
        except (TypeError, ValueError):
            raise ValueError(
                f"{col} must be a numeric value."
            )

        if not np.isfinite(value):
            raise ValueError(
                f"{col} must be a finite numeric value."
            )

    return True
# Define model paths
artifact_dir = Path("artifacts")

rf_model_path = artifact_dir / "random_forest_model.joblib"
xgb_model_path = artifact_dir / "xgboost_model.joblib"


# Load trained models
random_forest = joblib.load(rf_model_path)
xgboost = joblib.load(xgb_model_path)

def prepare_input(input_data):

    # Convert input dictionary into DataFrame
    input_df = pd.DataFrame([input_data])

    # Apply existing feature engineering
    featured_df = feature_engineering.create_features(input_df)

    # Remove columns not used as model predictors
    excluded_columns = ["year", "month", "n_grid_points"]

    featured_df = featured_df.drop(
        columns=excluded_columns,
        errors="ignore"
    )

    # Ensure all 9 district columns exist
    expected_districts = [
        "district_Alappuzha",
        "district_Ernakulam",
        "district_Kannur",
        "district_Kasaragod",
        "district_Kollam",
        "district_Kozhikode",
        "district_Malappuram",
        "district_Thiruvananthapuram",
        "district_Thrissur"
    ]

    for column in expected_districts:
        if column not in featured_df.columns:
            featured_df[column] = 0

    # Arrange columns in the same order as training
    feature_columns = [
        "chl", "fe", "no3", "nppv", "o2", "ph", "phyc",
        "po4", "si", "so", "thetao", "uo", "vo",
        "month_sin", "month_cos",
        *expected_districts
    ]

    featured_df = featured_df[feature_columns]

    return featured_df

def predict_species(input_data):

    # Step 1: Validate input
    validate_input(input_data)

    # Step 2: Prepare features
    prepared_input = prepare_input(input_data)

    # Step 3: Get Random Forest predictions and probabilities
    rf_prediction = random_forest.predict(prepared_input)
    rf_probabilities = random_forest.model.predict_proba(prepared_input)

    # Step 4: Get XGBoost predictions and probabilities
    xgb_prediction = xgboost.predict(prepared_input)
    xgb_probabilities = xgboost.model.predict_proba(prepared_input)

    # Step 5: Display probabilities
    print("\nRandom Forest Probabilities:")

    for species, probability in zip(
        random_forest.model.classes_,
        rf_probabilities[0]
    ):
        print(f"{species}: {probability:.2%}")

    print("\nXGBoost Probabilities:")

    for species, probability in zip(
        xgboost.classes_,
        xgb_probabilities[0]
    ):
        print(f"{species}: {probability:.2%}")

    # Step 6: Return predictions
    return {
        "Random Forest": rf_prediction[0],
        "XGBoost": xgb_prediction[0]
    }


# NEW INPUT DATA

input_data = {
    "year": 2025,
    "month": 12,
    "district": "Kollam",
    "chl": 0.089249,
    "fe": 0.001344,
    "no3": 0.456837,
    "nppv": 1.563649,
    "o2": 200.13267,
    "ph": 8.016219,
    "phyc": 0.5,
    "po4": 0.2,
    "si": 1.0,
    "so": 35.0,
    "thetao": 28.0,
    "uo": 0.1,
    "vo": 0.2
}



# ----------------------------------------
# GENERATE PREDICTIONS
# ----------------------------------------

predictions = predict_species(input_data)

print("\nDominant Fish Species Prediction")
print("-" * 40)

for model_name, species in predictions.items():
 print(f"{model_name}: {species}")

# Initialize feature engineering
feature_engineering = FeatureEngineering()

print("Models loaded successfully!")