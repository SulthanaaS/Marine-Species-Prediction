
import numpy as np
import pandas as pd


class FeatureEngineering:

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
       

        df = df.copy()

        # Validate required columns
        required_columns = ["month", "district"]

        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Missing column: {col}")

        # Cyclical month encoding
        df["month_sin"] = np.sin(
            2 * np.pi * df["month"] / 12
        )

        df["month_cos"] = np.cos(
            2 * np.pi * df["month"] / 12
        )

        # One-hot encode district
        df = pd.get_dummies(
            df,
            columns=["district"],
            dtype=int
        )

        return df

    def create_quarterly_features(self, df: pd.DataFrame) -> pd.DataFrame:

        df = df.copy()

        required_columns = ["financial_quarter", "district"]

        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Missing column: {col}")

    # Cyclical encoding of financial quarter
        df["quarter_sin"] = np.sin(
        2 * np.pi * df["financial_quarter"] / 4
    )

        df["quarter_cos"] = np.cos(
        2 * np.pi * df["financial_quarter"] / 4
    )

    # One-hot encoding of district
        df = pd.get_dummies(
        df,
        columns=["district"],
        dtype=int
    )

        return df
