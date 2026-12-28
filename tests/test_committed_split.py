"""Checks on the committed manifest and split in data/meta/. No images needed."""

import pandas as pd
import pytest
import sklearn

from busclf.paths import REPO_ROOT
from busclf.splits import generate_split, load_binary_task, verify_split

META = REPO_ROOT / "data" / "meta"


@pytest.fixture(scope="module")
def committed():
    manifest = pd.read_csv(META / "manifest.csv")
    split = pd.read_csv(META / "split.csv")
    data = load_binary_task(manifest, data_root="unused")
    return data, split


def test_committed_split_is_valid(committed):
    data, split = committed
    table = data.merge(split, on="rel_path", how="inner")
    assert len(table) == len(data) == len(split) == 2786
    assert table["split"].value_counts().to_dict() == {"train": 1766, "val": 516, "test": 504}
    verify_split(table)  # no group crosses a boundary, class ratios match


@pytest.mark.skipif(sklearn.__version__ != "1.6.1",
                    reason="StratifiedGroupKFold folds differ in other scikit-learn versions")
def test_code_regenerates_the_committed_split(committed):
    data, split = committed
    generated = generate_split(data)[["rel_path", "split"]]
    comparison = generated.merge(split, on="rel_path", suffixes=("_generated", "_committed"))
    assert len(comparison) == len(split)
    assert (comparison["split_generated"] == comparison["split_committed"]).all()
