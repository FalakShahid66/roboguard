import pandas as pd
import logging

logger = logging.getLogger(__name__)


class BaseProcessor:
    """Parent class: keeps its own copy of the data."""

    def __init__(self, df):
        self.df = df.copy()


class Cleaner(BaseProcessor):
    """Cleans the data. Inherits from BaseProcessor."""

    def sensor_columns(self):
        # Every column except the id, time, cycle and target columns
        skip = ["Num", "Timestamp", "cycle", "grip_lost"]
        return [c for c in self.df.columns if c not in skip]

    def fix_missing(self):
        cols = self.sensor_columns()

        # 1. Drop rows where every sensor value is empty
        before = len(self.df)
        self.df = self.df.dropna(subset=cols, how="all")
        logger.info("Dropped %d empty rows", before - len(self.df))

        # 2. Fill the remaining empty cells with the column median
        for col in cols:
            self.df[col] = self.df[col].fillna(self.df[col].median())
        return self.df

    def remove_duplicates(self):
        # Ignore Num and Timestamp because they are always different
        cols = self.sensor_columns() + ["cycle", "grip_lost"]
        before = len(self.df)
        self.df = self.df.drop_duplicates(subset=cols)
        logger.info("Dropped %d duplicate rows", before - len(self.df))
        return self.df

    def convert_types(self):
        # True/False -> 1/0 so the model can use it
        self.df["grip_lost"] = self.df["grip_lost"].astype(int)
        self.df["Robot_ProtectiveStop"] = self.df["Robot_ProtectiveStop"].astype(int)
        return self.df

    def add_temperature_band(self):
        # Split Temperature_J1 into 3 equal groups: low, medium, high
        self.df["temp_band"] = pd.qcut(
            self.df["Temperature_J1"], q=3, labels=["low", "medium", "high"]
        )
        return self.df

    def encode_temperature_band(self):
        # Turn text labels into numbers: low=0, medium=1, high=2
        mapping = {"low": 0, "medium": 1, "high": 2}
        self.df["temp_band_code"] = self.df["temp_band"].map(mapping).astype(int)
        return self.df