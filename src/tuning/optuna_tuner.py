import json
from pathlib import Path

import numpy as np
import pandas as pd
import optuna

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


class OptunaTuner:

    def __init__(self, n_trials=25, random_state=42):
        self.n_trials = n_trials
        self.random_state = random_state

    def tune(
        self,
        train_df,
        feature_columns,
        target_column="dominant_species",
        n_splits=3,
        experiment_name="random_forest"
    ):

        train_df = train_df.copy()
        train_df["date"] = pd.to_datetime(train_df["date"])

        unique_dates = np.array(
            sorted(train_df["date"].unique())
        )

        # Create expanding chronological validation folds
        date_groups = np.array_split(unique_dates, n_splits + 1)

        fold_indices = []

        for i in range(1, len(date_groups)):

            training_dates = np.concatenate(date_groups[:i])
            validation_dates = date_groups[i]

            if len(training_dates) == 0 or len(validation_dates) == 0:
                continue

            fold_indices.append(
                (training_dates, validation_dates)
            )

        if not fold_indices:
            raise ValueError("No valid time-series folds were created.")

        classes = sorted(train_df[target_column].unique())

        def objective(trial):

            params = {
                "n_estimators": trial.suggest_int(
                    "n_estimators", 100, 400, step=100
                ),

                "max_depth": trial.suggest_categorical(
                    "max_depth", [None, 5, 10, 15, 20]
                ),

                "min_samples_split": trial.suggest_int(
                    "min_samples_split", 2, 10
                ),

                "min_samples_leaf": trial.suggest_int(
                    "min_samples_leaf", 1, 5
                ),

                "max_features": trial.suggest_categorical(
                    "max_features", ["sqrt", "log2", None]
                ),

                "class_weight": trial.suggest_categorical(
                    "class_weight",
                    [None, "balanced", "balanced_subsample"]
                )
            }

            scores = []

            for train_dates, val_dates in fold_indices:

                fold_train = train_df[
                    train_df["date"].isin(train_dates)
                ]

                fold_val = train_df[
                    train_df["date"].isin(val_dates)
                ]

                X_fold_train = fold_train[feature_columns]
                y_fold_train = fold_train[target_column]

                X_fold_val = fold_val[feature_columns]
                y_fold_val = fold_val[target_column]

                model = RandomForestClassifier(
                    **params,
                    random_state=self.random_state,
                    n_jobs=-1
                )

                model.fit(X_fold_train, y_fold_train)

                predictions = model.predict(X_fold_val)

                score = f1_score(
                    y_fold_val,
                    predictions,
                    labels=classes,
                    average="macro",
                    zero_division=0
                )

                scores.append(score)

            return float(np.mean(scores))

        optuna.logging.set_verbosity(
            optuna.logging.WARNING
        )

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=self.random_state
            )
        )

        study.optimize(
            objective,
            n_trials=self.n_trials
        )

        best_params = study.best_params

        # Save best parameters
        output_path = Path("artifacts")
        output_path.mkdir(parents=True, exist_ok=True)

        params_path = output_path / (
            f"best_params_{experiment_name}.json"
        )

        params_path.write_text(
            json.dumps(best_params, indent=4)
        )

        print("\n========== OPTUNA RESULTS ==========")
        print(f"Best Macro F1: {study.best_value:.4f}")
        print("\nBest Hyperparameters:")

        for key, value in best_params.items():
            print(f"{key}: {value}")

        print(f"\nParameters saved at: {params_path}")

        return best_params