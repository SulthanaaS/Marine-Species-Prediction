
import pandas as pd
from src.utils.logger import get_logger
from src.utils.exceptions import PreprocessingError


class DataPreprocessing:

    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)

    
    def clean_data(self, df):

        try:
            self.logger.info("Starting data preprocessing")

            df = df.copy()

            # 1. Remove duplicate records
            initial_rows = len(df)
            df = df.drop_duplicates().copy()

            self.logger.info(
                f"Removed {initial_rows - len(df)} duplicate rows"
            )

            # 2. Standardize categorical columns
            categorical_columns = ["district", "species"]

            for col in categorical_columns:
                df[col] = df[col].astype("string").str.strip()

            # 3. Convert numerical columns
            numerical_columns = [
            "year", "month", "landing_mt",
            "chl", "fe", "no3", "nppv", "o2",
            "ph", "phyc", "po4", "si",
            "so", "thetao", "uo", "vo"
        ]

            for col in numerical_columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            # 4. Convert date
            df["date"] = pd.to_datetime(
                df["date"],
                errors="coerce"
        )

            # 5. Remove rows with missing landing values
            missing_target = df["landing_mt"].isna().sum()
            df = df.dropna(subset=["landing_mt"])

            self.logger.info(
                f"Removed {missing_target} rows with missing landing values"
        )

            # 6. Remove rows with invalid dates
            invalid_dates = df["date"].isna().sum()
            df = df.dropna(subset=["date"])

            self.logger.info(
                f"Removed {invalid_dates} rows with invalid dates"
        )

            self.logger.info(
                f"Preprocessing completed. Final shape: {df.shape}"
        )

            return df

        except Exception as e:
            self.logger.exception("Error during data preprocessing")
            raise PreprocessingError(
                f"Data preprocessing failed: {e}"
            )   from e


    def separate_features_target(self, df):

        try:
            X = df.drop(columns=["landing_mt"])
            y = df["landing_mt"]

            self.logger.info("Features and target separated")

            return X, y

        except Exception as e:
            self.logger.exception("Error separating features and target")
            raise PreprocessingError(
                f"Feature-target separation failed: {e}"
            ) from e
