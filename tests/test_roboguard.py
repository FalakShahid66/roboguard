import pytest

from core.loader import DataLoader
from core.pipeline import load_data, clean_data
from core.model import GripModel

DATA = "data/dataset_02052023.xlsx"


def test_loader_rejects_wrong_file_type():
    with pytest.raises(ValueError):
        DataLoader("notes.txt").load()


def test_loader_rejects_empty_file(tmp_path):
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("a,b,c\n")  # header only, no rows
    with pytest.raises(ValueError):
        DataLoader(str(empty_file)).load()


def test_cleaner_leaves_no_missing_and_no_duplicates():
    clean = clean_data(load_data(DATA))
    assert clean.isna().sum().sum() == 0
    skip = ["Num", "Timestamp", "temp_band", "temp_band_code"]
    cols = [c for c in clean.columns if c not in skip]
    assert clean.duplicated(subset=cols).sum() == 0


def test_model_metrics_between_0_and_1():
    clean = clean_data(load_data(DATA))
    small = clean.iloc[:3000]  # small sample, faster test
    results = GripModel(small, n_trees=20).train_and_test()
    for name, value in results.items():
        assert 0 <= value <= 1, name