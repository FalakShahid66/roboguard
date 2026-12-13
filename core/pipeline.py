import logging
import os

from core.loader import DataLoader
from core.cleaning import Cleaner
from core.analysis import Analyzer
from core.model import GripModel

logger = logging.getLogger(__name__)


def setup_logging():
    # Write log messages to reports/roboguard.log
    os.makedirs("reports", exist_ok=True)
    logging.basicConfig(
        filename="reports/roboguard.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def load_data(path):
    return DataLoader(path).load()


def clean_data(df):
    cleaner = Cleaner(df)
    cleaner.fix_missing()
    cleaner.remove_duplicates()
    cleaner.convert_types()
    cleaner.add_temperature_band()
    cleaner.encode_temperature_band()
    return cleaner.df


def analyze_data(df):
    analyzer = Analyzer(df)
    return {
        "describe": analyzer.describe(),
        "correlation": analyzer.correlation(),
        "outliers": analyzer.outlier_counts(),
    }


def missing_report(df):
    return Analyzer(df).missing_report()


def train_model(df, test_size=0.2, n_trees=100, use_scaling=True):
    gm = GripModel(df, test_size=test_size, n_trees=n_trees, use_scaling=use_scaling)
    metrics = gm.train_and_test()
    return {
        "metrics": metrics,
        "confusion": gm.confusion(),
        "importance": gm.feature_importance(),
    }


def summary_report(clean, model):
    m = model["metrics"]
    lines = [
        "RoboGuard summary report",
        "Rows after cleaning: " + str(len(clean)),
        "Grip-loss rows: " + str(int(clean["grip_lost"].sum())),
        "Accuracy: " + str(round(m["accuracy"], 3)),
        "Baseline accuracy (always False): " + str(round(m["baseline_accuracy"], 3)),
        "Precision: " + str(round(m["precision"], 3)),
        "Recall: " + str(round(m["recall"], 3)),
        "F1: " + str(round(m["f1"], 3)),
    ]
    return "\n".join(lines)


def save_output(df, path="reports/cleaned_data.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved cleaned data to %s", path)


def run_pipeline(path, test_size=0.2, n_trees=100, use_scaling=True):
    """load -> clean -> analyze -> model -> save"""
    try:
        raw = load_data(path)
        clean = clean_data(raw)
        analysis = analyze_data(clean)
        model = train_model(clean, test_size, n_trees, use_scaling)
        save_output(clean)
        return {"clean": clean, "analysis": analysis, "model": model}
    except Exception as e:
        logger.error("Pipeline failed: %s", e)
        raise


def to_csv_text(df):
    # Text of the cleaned data, used by the download button
    return df.to_csv(index=False)