
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from src.models.xgboost_model import XGBoostModel
from sklearn.model_selection import TimeSeriesSplit
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.data.data_splitter import DataSplitter
from src.models.random_forest_model import RandomForestModel


# 1. Load feature-engineered dataset
df = pd.read_csv(
    "data/processed/featured_dataset.csv"
)


# 2. Split data
splitter = DataSplitter()

X_train, X_test, y_train, y_test = splitter.split_data(df)

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# 3. Train Dummy Classifier
print("\n========== DUMMY CLASSIFIER ==========")

dummy_model = DummyClassifier(strategy="most_frequent")

dummy_model.fit(X_train, y_train)

dummy_predictions = dummy_model.predict(X_test)

print("Dummy Accuracy:",
      accuracy_score(y_test, dummy_predictions))

print("Dummy Macro F1:",
      f1_score(y_test, dummy_predictions,
               average="macro", zero_division=0))


# 4. Train Random Forest
print("\n========== RANDOM FOREST ==========")

rf_model = RandomForestModel()

rf_model.train(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

print("Random Forest Accuracy:",
      accuracy_score(y_test, rf_predictions))

print("Random Forest Macro F1:",
      f1_score(y_test, rf_predictions,
               average="macro", zero_division=0))


# 5. Classification report
print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        rf_predictions,
        zero_division=0
    )
)


# 6. Confusion matrix
print("\n========== CONFUSION MATRIX ==========")

labels = sorted(y_train.unique())

cm = confusion_matrix(
    y_test,
    rf_predictions,
    labels=labels
)

print("Class order:", labels)
print(cm)


# Train XGBoost
print("\n========== XGBOOST ==========")

xgb_model = XGBoostModel()

xgb_model.train(X_train, y_train)

xgb_predictions = xgb_model.predict(X_test)

print(
    "XGBoost Accuracy:",
    accuracy_score(y_test, xgb_predictions)
)

print(
    "XGBoost Macro F1:",
    f1_score(
        y_test,
        xgb_predictions,
        average="macro",
        zero_division=0
    )
)

print("\nXGBoost Classification Report:")

print(
    classification_report(
        y_test,
        xgb_predictions,
        zero_division=0
    )
)

# Feature Importance
import pandas as pd

importance = rf_model.model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== RANDOM FOREST FEATURE IMPORTANCE ==========")
print(feature_importance.to_string(index=False))

# Remove n_grid_points
X_train_without_grid = X_train.drop(columns=["n_grid_points"])
X_test_without_grid = X_test.drop(columns=["n_grid_points"])

# Train Random Forest
rf_without_grid = RandomForestModel()

rf_without_grid.train(
    X_train_without_grid,
    y_train
)

predictions_without_grid = rf_without_grid.predict(
    X_test_without_grid
)

print("\n========== RANDOM FOREST WITHOUT GRID POINTS ==========")

print(
    "Accuracy:",
    accuracy_score(y_test, predictions_without_grid)
)

print(
    "Macro F1:",
    f1_score(
        y_test,
        predictions_without_grid,
        average="macro",
        zero_division=0
    )
)

# TIME-BASED CROSS VALIDATION
print("\n========== TIME-BASED CROSS VALIDATION ==========")

df = pd.read_csv("data/processed/featured_dataset.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# Get unique dates
unique_dates = np.array(sorted(df["date"].unique()))

# Reserve the final 20% for testing
split_index = int(len(unique_dates) * 0.80)

# Use only the original training period for cross-validation
training_dates = unique_dates[:split_index]

tscv = TimeSeriesSplit(n_splits=3)

fold = 1
fold_scores = []

for train_idx, val_idx in tscv.split(training_dates):

    train_dates = training_dates[train_idx]
    val_dates = training_dates[val_idx]

    train_df = df[df["date"].isin(train_dates)]
    val_df = df[df["date"].isin(val_dates)]

    X_train_cv = train_df.drop(
        columns=["date", "year", "month", "dominant_species","n_grid_points"]
    )

    y_train_cv = train_df["dominant_species"]

    X_val_cv = val_df.drop(
        columns=["date", "year", "month", "dominant_species","n_grid_points"]
    )

    y_val_cv = val_df["dominant_species"]

    model = RandomForestModel()
    model.train(X_train_cv, y_train_cv)

    predictions = model.predict(X_val_cv)

    accuracy = accuracy_score(y_val_cv, predictions)

    macro_f1 = f1_score(
        y_val_cv,
        predictions,
        average="macro",
        zero_division=0
    )

    fold_scores.append(macro_f1)

    print(f"\nFold {fold}")
    print("Training months:", len(train_dates))
    print("Validation months:", len(val_dates))
    print("Accuracy:", accuracy)
    print("Macro F1:", macro_f1)

    fold += 1

print("\nAverage Macro F1:", np.mean(fold_scores))

# SPECIES DISTRIBUTION BY YEAR

print("\n========== SPECIES DISTRIBUTION BY YEAR ==========")

df = pd.read_csv("data/processed/featured_dataset.csv")

distribution = pd.crosstab(
    df["year"],
    df["dominant_species"]
)

print(distribution)


# BASELINE VS TUNED RANDOM FOREST

print("\n========== BASELINE VS TUNED RANDOM FOREST ==========")

df = pd.read_csv("data/processed/featured_dataset.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

unique_dates = np.array(sorted(df["date"].unique()))

# Reserve final 8 months for final testing
split_index = int(len(unique_dates) * 0.80)
training_dates = unique_dates[:split_index]

# Use the same three folds for both models
tscv = TimeSeriesSplit(n_splits=3)

classes = sorted(df["dominant_species"].unique())

baseline_scores = []
tuned_scores = []

for fold, (train_idx, val_idx) in enumerate(
    tscv.split(training_dates), start=1
):

    train_dates = training_dates[train_idx]
    val_dates = training_dates[val_idx]

    train_df = df[df["date"].isin(train_dates)]
    val_df = df[df["date"].isin(val_dates)]

    X_train = train_df.drop(
        columns=["date", "year", "month", "dominant_species"]
    )
    y_train = train_df["dominant_species"]

    X_val = val_df.drop(
        columns=["date", "year", "month", "dominant_species"]
    )
    y_val = val_df["dominant_species"]

    # Original Random Forest
    baseline_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    baseline_model.fit(X_train, y_train)
    baseline_predictions = baseline_model.predict(X_val)

    baseline_f1 = f1_score(
        y_val,
        baseline_predictions,
        labels=classes,
        average="macro",
        zero_division=0
    )

    # Tuned Random Forest
    tuned_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        min_samples_split=9,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    tuned_model.fit(X_train, y_train)
    tuned_predictions = tuned_model.predict(X_val)

    tuned_f1 = f1_score(
        y_val,
        tuned_predictions,
        labels=classes,
        average="macro",
        zero_division=0
    )

    baseline_scores.append(baseline_f1)
    tuned_scores.append(tuned_f1)

    print(f"\nFold {fold}")
    print(f"Baseline Macro F1: {baseline_f1:.4f}")
    print(f"Tuned Macro F1: {tuned_f1:.4f}")

print("\n========== FINAL COMPARISON ==========")

print("Baseline Average Macro F1:",
      np.mean(baseline_scores))

print("Tuned Average Macro F1:",
      np.mean(tuned_scores))


# FINAL EVALUATION OF TUNED RANDOM FOREST

print("\n========== FINAL TEST: TUNED RANDOM FOREST ==========")

df = pd.read_csv("data/processed/featured_dataset.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

unique_dates = np.array(sorted(df["date"].unique()))

split_index = int(len(unique_dates) * 0.80)

train_dates = unique_dates[:split_index]
test_dates = unique_dates[split_index:]

train_df = df[df["date"].isin(train_dates)]
test_df = df[df["date"].isin(test_dates)]

X_train = train_df.drop(
    columns=["date", "year", "month", "dominant_species","n_grid_points"]
)
y_train = train_df["dominant_species"]

X_test = test_df.drop(
    columns=["date", "year", "month", "dominant_species","n_grid_points"]
)
y_test = test_df["dominant_species"]

final_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=5,
    min_samples_split=9,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

final_model.fit(X_train, y_train)

predictions = final_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))

print(
    "Macro F1:",
    f1_score(y_test, predictions, average="macro", zero_division=0)
)

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))


# FINAL TEST - TUNED RANDOM FOREST (23 FEATURES)

print("\n========== FINAL TEST: TUNED RF (23 FEATURES) ==========")

df = pd.read_csv("data/processed/featured_dataset.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

unique_dates = np.array(sorted(df["date"].unique()))

split_index = int(len(unique_dates) * 0.80)

train_dates = unique_dates[:split_index]
test_dates = unique_dates[split_index:]

train_df = df[df["date"].isin(train_dates)]
test_df = df[df["date"].isin(test_dates)]

columns_to_drop = [
    "date",
    "year",
    "month",
    "dominant_species",
    "n_grid_points"
]

X_train = train_df.drop(columns=columns_to_drop)
y_train = train_df["dominant_species"]

X_test = test_df.drop(columns=columns_to_drop)
y_test = test_df["dominant_species"]

final_model = RandomForestModel()

final_model.train(X_train, y_train)

predictions = final_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))

print(
    "Macro F1:",
    f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )
)

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))


# XGBOOST TIME-BASED CROSS VALIDATION

print("\n========== XGBOOST TIME-BASED VALIDATION ==========")

df = pd.read_csv("data/processed/featured_dataset.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

unique_dates = np.array(sorted(df["date"].unique()))

split_index = int(len(unique_dates) * 0.80)
training_dates = unique_dates[:split_index]

columns_to_drop = [
    "date",
    "year",
    "month",
    "dominant_species",
    "n_grid_points"
]

tscv = TimeSeriesSplit(n_splits=3)

classes = sorted(df["dominant_species"].unique())

xgb_scores = []

for fold, (train_idx, val_idx) in enumerate(
    tscv.split(training_dates), start=1
):

    train_dates = training_dates[train_idx]
    val_dates = training_dates[val_idx]

    train_df = df[df["date"].isin(train_dates)]
    val_df = df[df["date"].isin(val_dates)]

    X_train = train_df.drop(columns=columns_to_drop)
    y_train = train_df["dominant_species"]

    X_val = val_df.drop(columns=columns_to_drop)
    y_val = val_df["dominant_species"]

    model = XGBoostModel()

    model.train(X_train, y_train)

    predictions = model.predict(X_val)

    macro_f1 = f1_score(
        y_val,
        predictions,
        labels=classes,
        average="macro",
        zero_division=0
    )

    xgb_scores.append(macro_f1)

    print(f"\nFold {fold}")
    print("Training months:", len(train_dates))
    print("Validation months:", len(val_dates))
    print("Macro F1:", macro_f1)

print("\nXGBoost Average Macro F1:", np.mean(xgb_scores))


# FINAL TEST - XGBOOST (23 FEATURES)

print("\n========== FINAL TEST: XGBOOST (23 FEATURES) ==========")

df = pd.read_csv("data/processed/featured_dataset.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

unique_dates = np.array(sorted(df["date"].unique()))

split_index = int(len(unique_dates) * 0.80)

train_dates = unique_dates[:split_index]
test_dates = unique_dates[split_index:]

train_df = df[df["date"].isin(train_dates)]
test_df = df[df["date"].isin(test_dates)]

columns_to_drop = [
    "date",
    "year",
    "month",
    "dominant_species",
    "n_grid_points"
]

X_train = train_df.drop(columns=columns_to_drop)
y_train = train_df["dominant_species"]

X_test = test_df.drop(columns=columns_to_drop)
y_test = test_df["dominant_species"]

xgb_model = XGBoostModel()

xgb_model.train(X_train, y_train)

predictions = xgb_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))

print(
    "Macro F1:",
    f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )
)

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))
