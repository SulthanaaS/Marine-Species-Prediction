
import pandas as pd

from src.utils.logger import get_logger
from src.utils.exceptions import DataValidationError


class DataValidation:


    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)

        self.required_columns = [
            "date",
            "year",
            "month",
            "district",
            "species",
            "landing_mt"
        ]

    def validate(self, df: pd.DataFrame) -> pd.DataFrame:

        self.logger.info("Starting dataset validation")

        try:
            # 1. Check whether DataFrame is empty
            if df.empty:
                raise DataValidationError(
                    "The dataset is empty."
                )

            # 2. Check for duplicate column names
            if df.columns.duplicated().any():
                raise DataValidationError(
                    "Duplicate column names found."
                )

            # 3. Check required columns
            missing_columns = [
                col for col in self.required_columns
                if col not in df.columns
            ]

            if missing_columns:
                raise DataValidationError(
                    f"Required columns missing: {missing_columns}"
                )

            self.logger.info("Required columns check passed")

            # 4. Check missing values
            missing_values = df.isnull().sum()
            missing_values = missing_values[missing_values > 0]

            if not missing_values.empty:
                self.logger.warning(
                    "Missing values detected:\n%s",
                    missing_values.to_string()
                )
            else:
                self.logger.info("No missing values detected")

            # 5. Validate month values
            months = pd.to_numeric(
                df["month"],
                errors="coerce"
            )

            if months.isnull().any() or not months.isin(
                range(1, 13)
            ).all():
                raise DataValidationError(
                    "Invalid month values. "
                    "Only values from 1 to 12 are allowed."
                )

            self.logger.info("Month validation passed")

            # 6. Validate year values
            years = pd.to_numeric(
                df["year"],
                errors="coerce"
            )

            if years.isnull().any():
                raise DataValidationError(
                    "Year contains missing or non-numeric values."
                )

            self.logger.info("Year validation passed")

            # 7. Validate date values
            dates = pd.to_datetime(
                df["date"],
                errors="coerce"
            )

            if dates.isnull().any():
                raise DataValidationError(
                    "Invalid or missing date values detected."
                )

            self.logger.info("Date validation passed")

            # 8. Validate landing_mt
            landing = pd.to_numeric(
                df["landing_mt"],
                errors="coerce"
            )

            if landing.isnull().any():
                raise DataValidationError(
                    "landing_mt contains missing or non-numeric values."
                )

            if (landing < 0).any():
                raise DataValidationError(
                    "Negative landing_mt values detected."
                )

            self.logger.info("Landing data validation passed")

            # 9. Validate environmental feature data types
            environmental_columns = [
                "chl", "fe", "no3", "nppv", "o2",
                "ph", "phyc", "po4", "si", "so",
                "thetao", "uo", "vo"
            ]

            available_env_columns = [
                col for col in environmental_columns
                if col in df.columns
            ]

            for col in available_env_columns:
                numeric_values = pd.to_numeric(
                    df[col],
                    errors="coerce"
                )

                invalid_values = (
                    df[col].notna() & numeric_values.isna()
                )

                if invalid_values.any():
                    raise DataValidationError(
                        f"Non-numeric values detected in {col}"
                    )

            self.logger.info(
                "Validated %d environmental columns",
                len(available_env_columns)
            )

            # 10. Check duplicate rows
            duplicate_count = df.duplicated().sum()

            if duplicate_count > 0:
                self.logger.warning(
                    "Found %d completely duplicated rows",
                    duplicate_count
                )
            else:
                self.logger.info("No duplicate rows detected")

            self.logger.info(
                "Dataset validation completed successfully"
            )

            return df

        except DataValidationError:
            self.logger.exception("Dataset validation failed")
            raise

        except Exception as error:
            self.logger.exception(
                "Unexpected error during data validation"
            )
            raise DataValidationError(
                f"Unexpected validation error: {error}"
            ) from error
