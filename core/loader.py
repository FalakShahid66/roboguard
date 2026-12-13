import logging
import pandas as pd

logger = logging.getLogger(__name__)


class DataLoader:
    """Loads a CSV or XLSX file and checks that it is valid."""

    REQUIRED_COLUMNS = ["Timestamp", "grip_lost"]

    def __init__(self, path):
        # path can be a text path or an uploaded file object (it has .name)
        self.path = path

    def load(self):
        name = getattr(self.path, "name", self.path)

        # 1. Read the file based on its type
        if name.endswith(".csv"):
            df = pd.read_csv(self.path)
        elif name.endswith(".xlsx"):
            df = pd.read_excel(self.path)
        else:
            raise ValueError("Only CSV or XLSX files are allowed")

        # 2. Check that the file is not empty
        if df.empty:
            raise ValueError("The file is empty")

        # 3. Remove extra spaces from column names ("cycle " -> "cycle")
        df.columns = df.columns.str.strip()

        # 4. Check that the required columns exist
        for col in self.REQUIRED_COLUMNS:
            if col not in df.columns:
                raise ValueError("Missing required column: " + col)

        # 5. Remove stray quote marks, then convert text to a real date-time
        df["Timestamp"] = df["Timestamp"].astype(str).str.strip('"')
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], format="ISO8601")

        logger.info("Loaded %d rows and %d columns", df.shape[0], df.shape[1])
        return df