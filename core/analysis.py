import logging
import pandas as pd

logger = logging.getLogger(__name__)


class Analyzer:
    """Gives statistics, correlations and outlier counts."""

    def __init__(self, df):
        self.df = df

    def sensor_columns(self):
        # Only the real sensor columns (no id, cycle, or target columns)
        skip = ["Num", "cycle", "grip_lost", "Robot_ProtectiveStop", "temp_band_code"]
        numeric = self.df.select_dtypes(include="number").columns
        return [c for c in numeric if c not in skip]

    def describe(self):
        return self.df[self.sensor_columns()].describe()

    def correlation(self):
        cols = self.sensor_columns() + ["grip_lost"]
        return self.df[cols].corr()

    def outlier_counts(self):
        # IQR rule: a value is an outlier if it is far below Q1 or far above Q3
        counts = {}
        for col in self.sensor_columns():
            q1 = self.df[col].quantile(0.25)
            q3 = self.df[col].quantile(0.75)
            iqr = q3 - q1
            low = q1 - 1.5 * iqr
            high = q3 + 1.5 * iqr
            outside = (self.df[col] < low) | (self.df[col] > high)
            counts[col] = int(outside.sum())
        logger.info("Outliers counted for %d columns", len(counts))
        return pd.Series(counts).sort_values(ascending=False)

    def missing_report(self):
        # Number of empty cells in each column (only columns that have some)
        missing = self.df.isna().sum()
        return missing[missing > 0]