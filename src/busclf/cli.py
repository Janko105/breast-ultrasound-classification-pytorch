"""Shared command-line setup for the scripts in scripts/."""

import argparse

from . import paths
from .train import NUM_EPOCHS


def base_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS,
                        help="training epochs (lower only for quick checks)")
    return parser


def load_data(with_boxes=True):
    """Link Kaggle inputs when running on Kaggle, then build the manifest,
    the split and the lesion boxes."""
    from .splits import prepare_data

    if paths._ON_KAGGLE:
        from .kaggle import link_kaggle_inputs
        link_kaggle_inputs()
    paths.ensure_output_dir()
    return prepare_data(with_boxes=with_boxes)


def parse_seeds(text):
    return [int(s) for s in text.split(",")]
