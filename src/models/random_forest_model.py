from sklearn.ensemble import RandomForestClassifier


class RandomForestModel:

    def __init__(self, model_params=None):

        default_params = {
            "n_estimators": 200,
            "max_depth": 10,
            "min_samples_split": 6,
            "min_samples_leaf": 1,
            "max_features": "log2",
            "class_weight": "balanced",
        }

        if model_params:
            default_params.update(model_params)

        self.model = RandomForestClassifier(
            **default_params,
            random_state=42,
            n_jobs=-1
        )

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        return self.model

    def predict(self, X_test):
        return self.model.predict(X_test)