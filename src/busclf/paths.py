"""Where the data, the metadata and the outputs live.

Every path can be overridden with an environment variable, so the same code
runs on Kaggle, on a workstation or in CI:

    BUS_DATA_ROOT   folder that contains BUSI/, BUSBRA/ and BUSUCLM/
    BUS_META_DIR    folder with manifest.csv and split.csv (default: data/meta in the repo)
    BUS_OUTPUT_DIR  where models, predictions and results are written
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

_ON_KAGGLE = Path("/kaggle/input").exists()

DATA_ROOT = Path(os.environ.get(
    "BUS_DATA_ROOT", "/kaggle/tmp/data" if _ON_KAGGLE else REPO_ROOT / "data" / "raw"))
META_DIR = Path(os.environ.get("BUS_META_DIR", REPO_ROOT / "data" / "meta"))
OUTPUT_DIR = Path(os.environ.get(
    "BUS_OUTPUT_DIR", "/kaggle/working" if _ON_KAGGLE else REPO_ROOT / "outputs"))


def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR
