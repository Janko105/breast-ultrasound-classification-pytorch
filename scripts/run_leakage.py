"""How much does the way of splitting inflate the reported result?

    python scripts/run_leakage.py           # (A) share of leaked images, no training
    python scripts/run_leakage.py --train   # (B) + train grouped vs. naive split (~2 h)

(A) The share of validation images that have a near-duplicate in training,
    under a naive (non-grouped) split, over 5 split seeds.
(B) Train the same model on the grouped and on the naive split.
(C) Decompose the naive model's validation AUC into leaked vs. clean images,
    corrected for the composition effect measured on the grouped model.
"""

import numpy as np
import pandas as pd

from busclf import paths
from busclf.cli import base_parser, load_data
from busclf.results import save_results, load_results
from busclf.splits import generate_split, mark_leaked
from busclf.stats import compare_runs, subset_auc_gap
from busclf.train import FINAL_CONFIG, run_configuration

LEAK_SEEDS = [1000, 1001, 1002, 1003, 1004]


def leaked_share(data):
    print("share of validation images with a duplicate in training:\n")
    grouped_val = mark_leaked(data).query("split == 'val'")
    print(f"  grouped split:     {int(grouped_val['leaked'].sum()):3d} / {len(grouped_val)}"
          f"   (must be 0)")

    shares = []
    for split_seed in LEAK_SEEDS:
        naive_val = mark_leaked(generate_split(data, split_seed, grouped=False)).query("split == 'val'")
        leaked = int(naive_val["leaked"].sum())
        shares.append(leaked / len(naive_val))
        print(f"  naive, seed {split_seed}: {leaked:3d} / {len(naive_val)}   ({shares[-1]:.1%})")
    print(f"\n  mean: {np.mean(shares):.1%} +- {np.std(shares, ddof=1):.1%}")

    naive_val = mark_leaked(generate_split(data, LEAK_SEEDS[0], grouped=False)).query("split == 'val'")
    print("\nleaked images by source:")
    print(naive_val.groupby("source")["leaked"].agg(images="size", leaked="sum", share="mean")
          .round(3))


def train_both(data, epochs):
    rows = []
    # arm 1: grouped split, the same for all runs; only the initialisation changes
    for seed in LEAK_SEEDS:
        rows.append(run_configuration("grouped_split", FINAL_CONFIG, seed,
                                      data[data["split"] == "train"],
                                      data[data["split"] == "val"], num_epochs=epochs))
        save_results(rows, "leak")
    # arm 2: naive split. Both the split and the initialisation change, because
    # every naive split is a different split -- a property of the experiment,
    # reported as a limitation.
    for seed in LEAK_SEEDS:
        naive = generate_split(data, seed, grouped=False)
        result = run_configuration("naive_split", FINAL_CONFIG, seed,
                                   naive[naive["split"] == "train"],
                                   naive[naive["split"] == "val"], num_epochs=epochs)
        result["split_seed"] = seed
        rows.append(result)
        save_results(rows, "leak")


def compare_arms():
    table = load_results("leak")
    naive = table.loc[table["config"] == "naive_split", "val_auc_final"]
    grouped = table.loc[table["config"] == "grouped_split", "val_auc_final"]
    result = compare_runs(naive, grouped)
    print(f"naive split    {naive.mean():.4f} +- {naive.std():.4f}  (n={len(naive)})")
    print(f"grouped split  {grouped.mean():.4f} +- {grouped.std():.4f}  (n={len(grouped)})")
    print(f"difference     {result['difference']:+.4f}   95% CI "
          f"[{result['ci_low']:+.4f}, {result['ci_high']:+.4f}]   p = {result['p_value']:.3f}")


def print_gap(title, gap, label_left, label_right):
    print(title)
    if gap is None:
        print("  one subset has a single class, skipped")
        return
    print(f"  {label_left:24} n={gap['n_left']:4d}  AUC {gap['auc_left']:.4f}")
    print(f"  {label_right:24} n={gap['n_right']:4d}  AUC {gap['auc_right']:.4f}")
    print(f"  {'gap':24} {gap['gap']:+.4f}")


def decompose_leakage(data, seed=LEAK_SEEDS[0]):
    """Leaked images are NOT a random subset: they belong to big groups, and a
    big group means a lesion imaged many times -- often because it was
    unclear. So the same decomposition is applied to the GROUPED model, where
    there is no leakage: that gap is the composition effect. The leakage
    effect is the difference of the two gaps."""
    group_size = data.groupby("group")["rel_path"].transform("size")
    size_by_path = dict(zip(data["rel_path"], group_size))

    grouped_pred = pd.read_csv(paths.OUTPUT_DIR / f"predictions_val_grouped_split_s{seed}.csv")
    composition = subset_auc_gap(grouped_pred, grouped_pred["rel_path"].map(size_by_path) >= 2)
    print_gap("grouped model (no leakage, the gap is composition):",
              composition, "from groups of size >= 2", "singletons")

    naive = mark_leaked(generate_split(data, seed, grouped=False))
    leaked_paths = set(naive.loc[naive["leaked"], "rel_path"])
    naive_pred = pd.read_csv(paths.OUTPUT_DIR / f"predictions_val_naive_split_s{seed}.csv")
    total = subset_auc_gap(naive_pred, naive_pred["rel_path"].isin(leaked_paths))
    print_gap("\nnaive model (the gap is composition AND leakage):", total, "leaked", "clean")

    if composition is not None and total is not None:
        print(f"\nnet leakage effect: {total['gap']:+.4f} - {composition['gap']:+.4f} "
              f"= {total['gap'] - composition['gap']:+.4f}")


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--train", action="store_true", help="run part (B), ~2 hours")
    args = parser.parse_args()

    _, data = load_data(with_boxes=False)
    print()
    leaked_share(data)

    if args.train:
        train_both(data, args.epochs)
    if (paths.OUTPUT_DIR / "results_leak.csv").exists():
        print()
        compare_arms()
    if (paths.OUTPUT_DIR / f"predictions_val_naive_split_s{LEAK_SEEDS[0]}.csv").exists():
        print()
        decompose_leakage(data)


if __name__ == "__main__":
    main()
