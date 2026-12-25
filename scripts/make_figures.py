"""Figures for the README, built only from saved results -- no number is typed in.

    python scripts/make_figures.py [--out figures]

Each figure is skipped (with a message) if the results it needs do not exist yet.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from busclf import paths
from busclf.augment import Augmentation
from busclf.cli import base_parser, load_data
from busclf.images import load_grayscale, resize_with_pad
from busclf.splits import expand_boxes
from busclf.train import FINAL_NAME


def save(figure, out_dir, name):
    figure.tight_layout()
    figure.savefig(out_dir / name, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"  {name}")


def augmentation_examples(data, out_dir):
    row = data[data["split"] == "train"].sample(1, random_state=3).iloc[0]
    image = resize_with_pad(load_grayscale(row["path"]), 128)[None]
    augmentation = Augmentation("weak")
    generator = torch.Generator().manual_seed(0)

    figure, axes = plt.subplots(1, 7, figsize=(16, 2.6))
    axes[0].imshow(image[0, 0], cmap="gray")
    axes[0].set_title("original", fontsize=9)
    for index in range(1, 7):
        axes[index].imshow(augmentation(image, generator)[0, 0], cmap="gray")
        axes[index].set_title(f"variant {index}", fontsize=9)
    for axis in axes:
        axis.axis("off")
    save(figure, out_dir, "augmentation.png")


def learning_curves(out_dir, seed=1000):
    path = paths.OUTPUT_DIR / f"history_{FINAL_NAME}_s{seed}.csv"
    if not path.exists():
        print(f"  learning_curves.png skipped ({path.name} missing)")
        return
    history = pd.read_csv(path)
    figure, axes = plt.subplots(1, 2, figsize=(13, 4))
    for axis, metric, label in [(axes[0], "auc", "AUC"), (axes[1], "loss", "loss")]:
        axis.plot(history["epoch"], history[metric], label="train")
        axis.plot(history["epoch"], history[f"val_{metric}"], label="validation")
        axis.set_xlabel("epoch")
        axis.set_ylabel(label)
        axis.legend()
        axis.grid(alpha=0.3)
    axes[1].set_ylim(0, 2)
    save(figure, out_dir, "learning_curves.png")


def params_vs_auc(out_dir):
    """Mean validation AUC against parameter count, for every configuration
    trained on the standard split (architecture comparisons and the noise study)."""
    frames = [pd.read_csv(p) for p in paths.OUTPUT_DIR.glob("results_*.csv")
              if p.stem in ("results_architecture", "results_noise")]
    if not frames:
        print("  params_vs_auc.png skipped (no results_architecture.csv / results_noise.csv)")
        return
    table = pd.concat(frames).groupby("config").agg(
        parameters=("parameters", "first"), auc=("val_auc_final", "mean"),
        runs=("val_auc_final", "size"))
    figure, axis = plt.subplots(figsize=(8, 5))
    for name, row in table.iterrows():
        axis.scatter(row["parameters"], row["auc"], s=40)
        axis.annotate(f"{name} (n={row['runs']})", (row["parameters"], row["auc"]),
                      textcoords="offset points", xytext=(5, 4), fontsize=9)
    axis.set_xscale("log")
    axis.set_xlabel("parameters (log scale)")
    axis.set_ylabel("validation AUC (mean over seeds)")
    axis.grid(alpha=0.3)
    save(figure, out_dir, "params_vs_auc.png")


def error_examples(out_dir):
    predictions_path = paths.OUTPUT_DIR / "predictions_test_final.csv"
    threshold_path = paths.OUTPUT_DIR / "chosen_threshold.json"
    if not predictions_path.exists() or not threshold_path.exists():
        print("  test_examples.png skipped (run scripts/evaluate_test.py --run-test first)")
        return
    predictions = pd.read_csv(predictions_path)
    threshold = json.loads(threshold_path.read_text())["threshold"]
    predictions["pred"] = (predictions["p"] >= threshold).astype(int)

    y, pred = predictions["y"], predictions["pred"]
    categories = [
        ("Missed malignancy", predictions[(y == 1) & (pred == 0)].sort_values("p")),
        ("False alarm", predictions[(y == 0) & (pred == 1)].sort_values("p", ascending=False)),
        ("True malignant", predictions[(y == 1) & (pred == 1)].sort_values("p", ascending=False)),
        ("True benign", predictions[(y == 0) & (pred == 0)].sort_values("p")),
    ]
    figure, axes = plt.subplots(4, 3, figsize=(9.5, 13))
    figure.suptitle(f"Model predictions on the test set\n"
                    f"p = estimated probability of malignancy (threshold {threshold:.4f})",
                    fontsize=12, y=0.995)
    for row_index, (title, subset) in enumerate(categories):
        for col in range(3):
            axis = axes[row_index, col]
            axis.axis("off")
            if col >= len(subset):
                continue
            row = subset.iloc[col]
            axis.imshow(load_grayscale(paths.DATA_ROOT / row["rel_path"]), cmap="gray")
            truth = "malignant" if row["y"] == 1 else "benign"
            decision = "malignant" if row["pred"] == 1 else "benign"
            axis.set_title(f"p = {row['p']:.2f}\ntrue: {truth} -> {decision}", fontsize=8)
        axes[row_index, 0].text(-0.12, 0.5, title, transform=axes[row_index, 0].transAxes,
                                fontsize=11, fontweight="bold", rotation=90,
                                va="center", ha="right")
    figure.tight_layout(rect=[0.03, 0, 1, 0.97])
    figure.savefig(out_dir / "test_examples.png", dpi=200, bbox_inches="tight")
    plt.close(figure)
    print("  test_examples.png")


def crop_examples(data, out_dir):
    row = data[(data["split"] == "train") & data["mask"].notna()].sample(1, random_state=1).iloc[0]
    image = load_grayscale(row["path"])
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("no crop", fontsize=9)
    for index, margin in enumerate([0.25, 1.00], start=1):
        y1, x1, y2, x2 = expand_boxes(pd.DataFrame([row]), margin)[0]
        axes[index].imshow(image[y1:y2, x1:x2], cmap="gray")
        axes[index].set_title(f"margin {margin}", fontsize=9)
    for axis in axes:
        axis.axis("off")
    save(figure, out_dir, "lesion_crop.png")


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--out", type=Path, default=paths.REPO_ROOT / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    _, data = load_data()
    print(f"\nwriting figures to {args.out}")
    augmentation_examples(data, args.out)
    crop_examples(data, args.out)
    learning_curves(args.out)
    params_vs_auc(args.out)
    error_examples(args.out)


if __name__ == "__main__":
    main()
