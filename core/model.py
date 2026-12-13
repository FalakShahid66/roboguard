import logging
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class GripModel:
    """Trains a Random Forest to predict grip_lost."""

    def __init__(self, df, test_size=0.2, n_trees=100, use_scaling=True):
        self.df = df
        self.test_size = test_size
        self.n_trees = n_trees
        self.use_scaling = use_scaling
        self.scaler = StandardScaler()
        self.model = RandomForestClassifier(
            n_estimators=n_trees, class_weight="balanced", random_state=42
        )

    def feature_columns(self):
        skip = ["Num", "Timestamp", "cycle", "grip_lost", "temp_band"]
        return [c for c in self.df.columns if c not in skip]

    def split(self):
        X = self.df[self.feature_columns()]
        y = self.df["grip_lost"]

        # Keep whole cycles together: rows of one cycle go to train OR test,
        # never both (rows from the same cycle are almost copies of each other)
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=self.test_size, random_state=1
        )
        train_idx, test_idx = next(splitter.split(X, y, groups=self.df["cycle"]))
        return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]

    def train_and_test(self):
        X_train, X_test, y_train, y_test = self.split()

        # Fit the scaler on training data ONLY (avoids data leakage)
        if self.use_scaling:
            X_train = self.scaler.fit_transform(X_train)
            X_test = self.scaler.transform(X_test)

        self.model.fit(X_train, y_train)
        pred = self.model.predict(X_test)

        self.y_test = y_test
        self.pred = pred
        return {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "baseline_accuracy": 1 - y_test.mean(),
        }

    def confusion(self):
        return confusion_matrix(self.y_test, self.pred)

    def feature_importance(self, top=10):
        # Which sensors the forest used most
        names = self.feature_columns()
        values = self.model.feature_importances_
        table = pd.Series(values, index=names).sort_values(ascending=False)
        return table.head(top)