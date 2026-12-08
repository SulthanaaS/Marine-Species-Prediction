import pandas as pd


class DataSplitter:

    def split_data(self, df: pd.DataFrame):

        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

        unique_dates = sorted(df["date"].unique())

        split_index = int(len(unique_dates) * 0.80)

        train_dates = unique_dates[:split_index]
        test_dates = unique_dates[split_index:]

        train_df = df[df["date"].isin(train_dates)].copy()
        test_df = df[df["date"].isin(test_dates)].copy()

        target_column = "dominant_species"

        excluded_columns = [
            "date",
            "species",
            "year",
            "month",
            "n_grid_points",
            target_column
        ]

        feature_columns = [
            col for col in df.columns
            if col not in excluded_columns
        ]

        X_train = train_df[feature_columns]
        X_test = test_df[feature_columns]

        y_train = train_df[target_column]
        y_test = test_df[target_column]

        return (
            X_train,
            X_test,
            y_train,
            y_test,
            train_df,
            feature_columns
        )