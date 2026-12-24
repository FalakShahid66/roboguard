import logging
import os

from core.loader import DataLoader
from core.cleaning import Cleaner
from core.analysis import Analyzer
from core.model import GripModel

# Makes a logger, used to write messages about what the program is doing.
logger = logging.getLogger(__name__)


def setup_logging():
    # Sets up the log file, so messages are saved in reports/roboguard.log.
    # Write log messages to reports/roboguard.log
    # os.makedirs creates a new folder called "reports" if it does not already exist, so the log file can be saved inside it.
    os.makedirs("reports", exist_ok=True) # exist_ok=True means "if the folder is already there, do nothing and do not give an error".
    logging.basicConfig(
        filename="reports/roboguard.log",
        level=logging.INFO, # keeps normal information messages and anything more serious (warnings and errors).
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def load_data(path):
    # Reads the CSV or XLSX file and gives back the data table.
    return DataLoader(path).load()


def clean_data(df):
    # Cleans the data step by step: fills missing values, removes duplicates, fixes types, adds temperature bands.
    cleaner = Cleaner(df)
    cleaner.fix_missing()
    cleaner.remove_duplicates()
    cleaner.convert_types()
    cleaner.add_temperature_band()
    cleaner.encode_temperature_band()
    return cleaner.df


def analyze_data(df):
    # Calculates the statistics, the correlations and the outlier counts of the data.
    analyzer = Analyzer(df)
    return {
        "describe": analyzer.describe(),
        "correlation": analyzer.correlation(),
        "outliers": analyzer.outlier_counts(),
    }


def missing_report(df):
    # Gives a report of how many values are missing in each column.
    return Analyzer(df).missing_report()


def train_model(df, test_size=0.2, n_trees=100, use_scaling=True):
    # Trains the Random Forest and gives back the scores, the confusion matrix and the important sensors.
    gm = GripModel(df, test_size=test_size, n_trees=n_trees, use_scaling=use_scaling)
    metrics = gm.train_and_test()
    return {
        "metrics": metrics,
        "confusion": gm.confusion(),
        "importance": gm.feature_importance(),
    }


def summary_report(clean, model):
    # Makes a short text report with the number of rows and the model scores.
    m = model["metrics"]
    lines = [
        "RoboGuard summary report",
        "Rows after cleaning: " + str(len(clean)),
        "Grip-loss rows: " + str(int(clean["grip_lost"].sum())),
        # it takes the precision score from m, rounds it to 3 decimal places, turns it into text with str,
        #  and joins it to the word "Precision: ".
        "Accuracy: " + str(round(m["accuracy"], 3)),
        "Baseline accuracy (always False): " + str(round(m["baseline_accuracy"], 3)),
        "Precision: " + str(round(m["precision"], 3)),
        "Recall: " + str(round(m["recall"], 3)),
        "F1: " + str(round(m["f1"], 3)),
    ]
    return "\n".join(lines)


def save_output(df, path="reports/cleaned_data.csv"):
    # Saves the cleaned data as a CSV file and writes a log message.
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved cleaned data to %s", path) # %s is replaced by the file path


def run_pipeline(path, test_size=0.2, n_trees=100, use_scaling=True):
    # Runs all the steps one after another, and writes an error to the log if something fails.
    """load -> clean -> analyze -> model -> save"""
    try:
        raw = load_data(path)
        clean = clean_data(raw)
        analysis = analyze_data(clean)
        model = train_model(clean, test_size, n_trees, use_scaling)
        save_output(clean)
        return {"clean": clean, "analysis": analysis, "model": model}
    except Exception as e:
        # writes an error message in the log file, and %s is replaced by the error text e
        logger.error("Pipeline failed: %s", e)
        raise


def to_csv_text(df):
    # Turns the cleaned data into CSV text for the download button.
    # Text of the cleaned data, used by the download button
    return df.to_csv(index=False)
