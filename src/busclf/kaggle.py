"""Kaggle-specific setup: find the attached input datasets and link them under
DATA_ROOT with stable names. Nothing else in the package knows about Kaggle."""

import os
from pathlib import Path

from .paths import DATA_ROOT

KAGGLE_INPUT = Path("/kaggle/input")


def find_path_by_name(name, root=KAGGLE_INPUT):
    """Find a file or folder with this name anywhere under root.
    With several matches, return the shallowest one."""
    matches = sorted(root.rglob(name), key=lambda path: len(path.parts))
    if not matches:
        raise RuntimeError(
            f"'{name}' not found under {root}. Did you attach the dataset with Add Input?")
    return matches[0]


def link_dataset(link_name, marker_name, use_parent):
    """Create DATA_ROOT/link_name -> the folder that contains the marker.

    use_parent=True   the marker is a file or subfolder, link its parent
    use_parent=False  the marker is the folder itself
    """
    link_path = DATA_ROOT / link_name
    if link_path.exists():
        print(f"{link_name}: already linked")
        return
    found = find_path_by_name(marker_name)
    target = found.parent if use_parent else found
    os.symlink(target, link_path)
    print(f"{link_name}: {target}")


def link_kaggle_inputs():
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    link_dataset("BUSI", "Dataset_BUSI_with_GT", use_parent=False)
    link_dataset("BUSBRA", "bus_data.csv", use_parent=True)
    link_dataset("BUSUCLM", "bus_uclm_separated", use_parent=True)
