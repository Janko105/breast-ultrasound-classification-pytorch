"""Canonical storage of experiment results.

Every experiment writes results_<name>.csv with a fixed schema, and every
analysis reads ONLY from those files. That makes hard-coding a number like
0.8437 impossible: if a file is missing, the analysis fails at once with a
clear message instead of comparing against a stale value.
"""

import pandas as pd

from . import paths

RESULT_SCHEMA = ["experiment", "config", "seed", "parameters", "train_size", "val_size",
                 "val_auc_smoothed", "val_auc_final", "train_auc", "minutes"]


def save_results(rows, experiment, output_dir=None):
    output_dir = output_dir or paths.ensure_output_dir()
    table = pd.DataFrame(rows)
    table["experiment"] = experiment
    for column in RESULT_SCHEMA:
        if column not in table.columns:
            table[column] = None
    extra = [c for c in table.columns if c not in RESULT_SCHEMA]
    table = table[RESULT_SCHEMA + extra]

    path = output_dir / f"results_{experiment}.csv"
    table.to_csv(path, index=False)
    print(f"  saved {path.name} ({len(table)} rows)")
    return table


def load_results(experiment, output_dir=None):
    output_dir = output_dir or paths.OUTPUT_DIR
    path = output_dir / f"results_{experiment}.csv"
    assert path.exists(), (
        f"{path.name} not found. Run the '{experiment}' experiment first. "
        f"Available: {sorted(p.name for p in output_dir.glob('results_*.csv'))}")
    return pd.read_csv(path)


def results_exist(experiment, output_dir=None):
    return ((output_dir or paths.OUTPUT_DIR) / f"results_{experiment}.csv").exists()


def summarize_results(experiment, metric="val_auc_final", output_dir=None):
    table = load_results(experiment, output_dir)
    summary = table.groupby("config")[metric].agg(["mean", "std", "count"])
    return summary.sort_values("mean", ascending=False).round(4)
