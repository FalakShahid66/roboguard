import logging
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

# Makes a logger, used to write messages about what the program is doing.
logger = logging.getLogger(__name__)


class GripModel:
    """Trains a Random Forest to predict grip_lost."""
    
    def __init__(self, df, test_size=0.2, n_trees=100, use_scaling=True):
        # Saves the data and the settings, and creates the scaler and the Random Forest.
        # A Random Forest is a model made of many small decision trees that vote together to give one answer.
        # A decision tree is a set of yes/no questions about your sensor values.
        #  Many trees: Because every tree is a little different, their mistakes cancel each other out.
        self.df = df
        self.test_size = test_size # saves the proportion of data to use for testing (the rest is used for training)
        self.n_trees = n_trees # saves the number of trees

        # saves the choice of the "Use scaling" checkbox (True or False) inside the object
        self.use_scaling = use_scaling # so later train_and_test can check it and decide whether to scale the data or not.

        # creates a scaler tool that puts all sensor values on a similar scale (around 0), 
        # so sensors with big numbers do not dominate sensors with small numbers.
        self.scaler = StandardScaler() 

        # creates the Random Forest model and saves it inside the object,
        #  so later functions can train it (fit) and use it to predict. 
        self.model = RandomForestClassifier(
            # n_estimators=n_trees sets how many trees are in the forest ( 100 by default).
            # class_weight="balanced" tells the model to pay more attention to the rare grip_lost rows, so it does not ignore them.
            # random_state=42 makes the model give the same results every time it is run, so you can compare different settings fairly.
            n_estimators=n_trees, class_weight="balanced", random_state=42
        )

    def feature_columns(self):
        # Gives the list of sensor columns the model will learn from (skips ID, time and target columns).
        skip = ["Num", "Timestamp", "cycle", "grip_lost", "temp_band"]
        return [c for c in self.df.columns if c not in skip]

    def split(self):
        # Splits the data into a training part and a testing part, keeping each cycle in one part only.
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
        # Trains the model on the training data, tests it on the test data, and returns the scores.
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
        # Gives the confusion matrix: how many predictions were right and wrong.
        return confusion_matrix(self.y_test, self.pred)

    def feature_importance(self, top=10):
        # Gives the top sensors that the model used the most, with their importance score.
        # Which sensors the forest used most
        names = self.feature_columns()
        values = self.model.feature_importances_
        table = pd.Series(values, index=names).sort_values(ascending=False)
        return table.head(top)
