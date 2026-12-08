import pandas as pd
import joblib
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.utils.logger import get_logger

from src.data.data_ingestion import DataIngestion
from src.data.data_validation import DataValidation
from src.data.data_splitter import DataSplitter

from src.preprocessing.preprocessor import DataPreprocessing
from src.preprocessing.target_builder import TargetBuilder
from src.preprocessing.feature_engineering import FeatureEngineering

from src.models.random_forest_model import RandomForestModel
from src.models.xgboost_model import XGBoostModel
from src.tuning.optuna_tuner import OptunaTuner

logger = get_logger(__name__)


def main():

    try:
        logger.info("Kerala Fisheries ML pipeline started")

        # ----------------------------------------
        # STEP 1: DATA INGESTION
        # ----------------------------------------

        ingestion = DataIngestion()

        file_path = "data/raw/Complete_final_data.csv"

        df = ingestion.load_csv(file_path)

        # ----------------------------------------
        # STEP 2: DATA VALIDATION
        # ----------------------------------------

        validation = DataValidation()

        validated_df = validation.validate(df)

        # ----------------------------------------
        # STEP 3: DATA PREPROCESSING
        # ----------------------------------------

        preprocessing = DataPreprocessing()

        cleaned_df = preprocessing.clean_data(validated_df)

        logger.info(
            "Data preprocessing completed. Shape: %s",
            cleaned_df.shape
        )

        # ----------------------------------------
        # STEP 4: TARGET CONSTRUCTION
        # ----------------------------------------

        target_builder = TargetBuilder()

        target_df = target_builder.create_top1_target(cleaned_df)

        logger.info(
            "Target construction completed. Shape: %s",
            target_df.shape
        )

        logger.info(
            "Dominant species distribution:\n%s",
            target_df["dominant_species"].value_counts()
        )

        # ----------------------------------------
        # STEP 5: FEATURE ENGINEERING
        # ----------------------------------------

        feature_engineering = FeatureEngineering()

        featured_df = feature_engineering.create_features(target_df)

        logger.info(
            "Feature engineering completed. Shape: %s",
            featured_df.shape
        )

        # STEP 6 TRAIN-TEST SPLIT
        splitter = DataSplitter()

        (
    X_train,
    X_test,
    y_train,
    y_test,
    train_df,
    feature_columns
        ) = splitter.split_data(featured_df)

        logger.info("Data splitting completed")
        logger.info("Training features shape: %s", X_train.shape)
        logger.info("Testing features shape: %s", X_test.shape)

        logger.info("Training target distribution:\n%s", y_train.value_counts())
        logger.info("Testing target distribution:\n%s", y_test.value_counts())

        print("\nFeature columns:")
        print(X_train.columns.tolist())
        # ----------------------------------------
# STEP 7 OPTUNA HYPERPARAMETER TUNING

        logger.info("Starting Optuna hyperparameter tuning")

        tuner = OptunaTuner(
    n_trials=25,
    random_state=42
)

        best_params = tuner.tune(
            train_df=train_df,
            feature_columns=feature_columns,
            target_column="dominant_species",
            n_splits=3,
            experiment_name="random_forest"
)

        logger.info("Optuna tuning completed")
        logger.info("Best parameters: %s", best_params)
        

        # STEP 8 MODEL TRAINING

        artifact_dir = Path("artifacts")
        artifact_dir.mkdir(parents=True, exist_ok=True)

        model_file_names = {
    "Random Forest": "random_forest_model.joblib",
    "XGBoost": "xgboost_model.joblib"
}

        models = {
    "Random Forest": RandomForestModel(
        model_params=best_params
    ),
    "XGBoost": XGBoostModel()
}

        model_results = {}

        for model_name, model in models.items():

            logger.info("Training %s model", model_name)

            model.train(X_train, y_train)

            model_path = artifact_dir / model_file_names[model_name]

            joblib.dump(model, model_path)

            logger.info("%s model saved at %s", model_name, model_path)

            predictions = model.predict(X_test)

            model_results[model_name] = predictions

            logger.info("%s training completed", model_name)

        # ----------------------------------------
        # STEP 8: MODEL EVALUATION
        # ----------------------------------------

        print("\n" + "=" * 60)
        print("MODEL EVALUATION RESULTS")
        print("=" * 60)

        class_labels = sorted(y_train.unique())

        for model_name, predictions in model_results.items():

            accuracy = accuracy_score(y_test, predictions)

            macro_f1 = f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )

            print(f"\nModel: {model_name}")
            print("-" * 60)

            print(f"Accuracy: {accuracy:.4f}")
            print(f"Macro F1 Score: {macro_f1:.4f}")

            print("\nClassification Report:")

            print(
                classification_report(
                    y_test,
                    predictions,
                    labels=class_labels,
                    zero_division=0
                )
            )

            print("Confusion Matrix:")

            print(
                confusion_matrix(
                    y_test,
                    predictions,
                    labels=class_labels
                )
            )

        logger.info("Model training and evaluation completed")
        logger.info("Kerala Fisheries ML pipeline completed successfully")

    except Exception:
        logger.exception("Kerala Fisheries ML pipeline failed")
        raise


if __name__ == "__main__":
    main()
