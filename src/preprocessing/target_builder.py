
import pandas as pd

from src.utils.logger import get_logger
from src.utils.exceptions import PreprocessingError


class TargetBuilder:

    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)

    def create_target(self, df):

        try:
            self.logger.info("Starting target construction")

            # 1. Define grouping columns
            group_columns = ["district", "year", "month"]

            # 2. Validate required columns
            required_columns = group_columns + [
                "species",
                "landing_mt"
            ]

            missing_columns = [
                col for col in required_columns
                if col not in df.columns
            ]

            if missing_columns:
                raise ValueError(
                    f"Missing required columns: {missing_columns}"
                )

            # 3. Find the row with maximum landing
            idx = df.groupby(group_columns)[
                "landing_mt"
            ].idxmax()

            dominant_df = df.loc[idx].copy()

            # 4. Exclude groups with zero total landing
            dominant_df = dominant_df[
                dominant_df["landing_mt"] > 0
            ].copy()

            # 5. Rename species as target
            dominant_df = dominant_df.rename(
                columns={"species": "dominant_species"}
            )

            # 6. Remove landing quantity to prevent target leakage
            dominant_df = dominant_df.drop(
                columns=["landing_mt"]
            )

            self.logger.info(
                f"Target construction completed. "
                f"Final shape: {dominant_df.shape}"
            )

            self.logger.info(
                f"Number of species classes: "
                f"{dominant_df['dominant_species'].nunique()}"
            )

            return dominant_df.reset_index(drop=True)

        except Exception as e:

            self.logger.exception(
                "Error during target construction"
            )

            raise PreprocessingError(
                f"Target construction failed: {e}"
            ) from e
    def create_top1_target(self, df: pd.DataFrame) -> pd.DataFrame:

        group_columns = ["date", "year", "month", "district"]

        required_columns = group_columns + [
            "species",
            "landing_mt"
        ]

        # Validate required columns
        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        # Selected species
        species_list = [
            "Anchovies",
            "Catfish",
            "Mackerel",
            "Crabs",
            "Oil Sardine",
            "Penaeid Prawn",
            "Pomfret",
            "Seer Fish",
            "Cephalopods",
            "Elasmobranches"
        ]

        # Identify environmental features
        feature_columns = [
            col for col in df.columns
            if col not in group_columns + [
                "species", "landing_mt"
            ]
        ]

        # Check environmental consistency within each group
        consistency = (
            df.groupby(group_columns)[feature_columns]
            .nunique(dropna=False)
        )

        if (consistency > 1).any().any():
            raise ValueError(
                "Environmental values differ within a district-month."
            )

        # Keep one environmental record per district-month
        feature_data = (
            df.groupby(group_columns, as_index=False)[feature_columns]
            .first()
        )

        # Sum landing quantities for each species
        landing_data = df.pivot_table(
            index=group_columns,
            columns="species",
            values="landing_mt",
            aggfunc="sum",
            fill_value=0
        )

        # Ensure all selected species are available
        landing_data = landing_data.reindex(
            columns=species_list,
            fill_value=0
        )

        # Find species with maximum landing
        dominant_species = landing_data.idxmax(axis=1)

        # Add target column
        target_data = dominant_species.rename(
            "dominant_species"
        ).reset_index()

        # Combine environmental features and target
        final_data = feature_data.merge(
            target_data,
            on=group_columns,
            how="inner",
            validate="one_to_one"
        )

        return final_data
