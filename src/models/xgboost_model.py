
from xgboost import XGBClassifier


class XGBoostModel:

    def __init__(self):

        self.model = XGBClassifier(
            objective="multi:softprob",
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1
        )

        self.classes_ = None

    def train(self, X_train, y_train):

        self.classes_ = sorted(y_train.unique())

        class_mapping = {
            label: index
            for index, label in enumerate(self.classes_)
        }

        y_encoded = y_train.map(class_mapping)

        self.model.fit(X_train, y_encoded)

        return self.model

    def predict(self, X_test):

        predictions = self.model.predict(X_test)

        return [
            self.classes_[int(prediction)]
            for prediction in predictions
        ]
