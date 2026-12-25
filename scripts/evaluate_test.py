"""Final evaluation of the 8-model ensemble.

    python scripts/evaluate_test.py              # choose the threshold on validation only
    python scripts/evaluate_test.py --run-test   # then, ONCE, evaluate on the test set

The decision threshold is chosen on the validation set for a target
sensitivity of 0.90 and frozen before the test set is touched. Run the test
only when architecture, ensemble, threshold and split are all final; nothing
may change afterwards.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from busclf import paths
from busclf.cli import base_parser, load_data, parse_seeds
from busclf.stats import bootstrap_interval, metrics_at_threshold, threshold_for_sensitivity
from busclf.train import FINAL_NAME, load_model, model_path, predict_proba

FINAL_SEEDS = [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007]
TARGET_SENSITIVITY = 0.90


def ensemble_predict(table, seeds, name=FINAL_NAME):
    """Mean of the probabilities of all ensemble members."""
    columns = []
    for seed in seeds:
        path = model_path(name, seed)
        assert path.exists(), f"{path.name} not found; run scripts/run_noise.py first"
        model, config = load_model(path)
        columns.append(predict_proba(model, table, config))
    return np.mean(columns, axis=0), np.array(columns)


def choose_threshold(val_part, seeds):
    print("choosing the threshold on validation (the test set is not touched)")
    val_probabilities, val_columns = ensemble_predict(val_part, seeds)
    val_labels = val_part["y"].values
    for seed, column in zip(seeds, val_columns):
        print(f"  seed {seed}: AUC {roc_auc_score(val_labels, column):.4f}")
    val_auc = roc_auc_score(val_labels, val_probabilities)
    print(f"  ensemble:  AUC {val_auc:.4f}")

    threshold = threshold_for_sensitivity(val_labels, val_probabilities, TARGET_SENSITIVITY)
    val_metrics = metrics_at_threshold(val_labels, val_probabilities, threshold)
    print(f"\nthreshold: {threshold:.4f}   (validation: sensitivity "
          f"{val_metrics['sensitivity']:.3f}, specificity {val_metrics['specificity']:.3f})")
    print("note: the validation sensitivity is a consequence of choosing the threshold, not a result")

    with open(paths.OUTPUT_DIR / "chosen_threshold.json", "w") as handle:
        json.dump({"config": FINAL_NAME, "seeds": seeds,
                   "target_sensitivity": TARGET_SENSITIVITY, "threshold": threshold,
                   "val_auc": val_auc}, handle, indent=2)
    return threshold, val_metrics


def evaluate_test(test_part, seeds, threshold, val_metrics):
    print(f"\n{'=' * 68}\nTEST SET: {len(test_part)} images, {int(test_part['y'].sum())} malignant, "
          f"{test_part['group'].nunique()} groups\n{'=' * 68}")

    probabilities, _ = ensemble_predict(test_part, seeds)
    labels = test_part["y"].values
    # predictions are saved at once; every later analysis works on this file
    predictions = test_part.assign(p=probabilities)
    predictions[["rel_path", "source", "y", "p", "group", "birads", "device"]].to_csv(
        paths.OUTPUT_DIR / "predictions_test_final.csv", index=False)

    auc = roc_auc_score(labels, probabilities)
    auc_low, auc_high = bootstrap_interval(predictions, lambda part: roc_auc_score(part["y"], part["p"]))
    print(f"\nAUC          {auc:.4f}   95% CI [{auc_low:.4f}, {auc_high:.4f}]")

    metrics = metrics_at_threshold(labels, probabilities, threshold)

    def metric_interval(name):
        return bootstrap_interval(predictions, lambda part: metrics_at_threshold(
            part["y"].values, part["p"].values, threshold)[name])

    sens_low, sens_high = metric_interval("sensitivity")
    spec_low, spec_high = metric_interval("specificity")
    print(f"threshold    {threshold:.4f}  (chosen on validation)")
    print(f"sensitivity  {metrics['sensitivity']:.4f}   95% CI [{sens_low:.4f}, {sens_high:.4f}]")
    print(f"specificity  {metrics['specificity']:.4f}   95% CI [{spec_low:.4f}, {spec_high:.4f}]")
    print(f"PPV {metrics['ppv']:.4f}   NPV {metrics['npv']:.4f}")

    print("\nconfusion matrix")
    print("                 pred. benign  pred. malignant")
    print(f"  benign       {metrics['tn']:>12}  {metrics['fp']:>15}")
    print(f"  malignant    {metrics['fn']:>12}  {metrics['tp']:>15}")
    print(f"\nshift from validation: sensitivity "
          f"{metrics['sensitivity'] - val_metrics['sensitivity']:+.4f}, specificity "
          f"{metrics['specificity'] - val_metrics['specificity']:+.4f}")

    print("\nAUC by source:")
    for source, part in predictions.groupby("source"):
        if part["y"].nunique() < 2:
            continue
        low, high = bootstrap_interval(part, lambda sub: roc_auc_score(sub["y"], sub["p"]),
                                       n_repeats=1000)
        print(f"  {source:8s} n={len(part):4d}  groups {part['group'].nunique():4d}  "
              f"AUC {roc_auc_score(part['y'], part['p']):.4f}  [{low:.4f}, {high:.4f}]")

    birads_rows = predictions.dropna(subset=["birads"])
    if len(birads_rows):
        birads_rows = birads_rows.assign(
            correct=((birads_rows["p"] >= threshold).astype(int) == birads_rows["y"]).astype(int))
        print("\naccuracy by BI-RADS category:")
        print(birads_rows.groupby("birads").agg(
            n=("y", "size"), malignant=("y", "sum"), accuracy=("correct", "mean")).round(3))
        print(f"\non the same {len(birads_rows)} images:")
        print(f"  BI-RADS category as a predictor: AUC "
              f"{roc_auc_score(birads_rows['y'], birads_rows['birads']):.4f}")
        print(f"  model:                           AUC "
              f"{roc_auc_score(birads_rows['y'], birads_rows['p']):.4f}")

    plot_roc(labels, probabilities, auc, metrics, threshold)


def plot_roc(labels, probabilities, auc, metrics, threshold):
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fpr, tpr, _ = roc_curve(labels, probabilities)
    axes[0].plot(fpr, tpr, label=f"ensemble, AUC {auc:.3f}")
    axes[0].plot(1 - metrics["specificity"], metrics["sensitivity"], "ro", markersize=9,
                 label=f"operating point, threshold {threshold:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.8)
    axes[0].set_xlabel("1 - specificity")
    axes[0].set_ylabel("sensitivity")
    axes[0].set_title("ROC on the test set")
    axes[0].legend()

    axes[1].hist(probabilities[labels == 0], bins=30, alpha=0.6, label="benign", color="tab:blue")
    axes[1].hist(probabilities[labels == 1], bins=30, alpha=0.6, label="malignant", color="tab:red")
    axes[1].axvline(threshold, color="k", linestyle="--", label="threshold")
    axes[1].set_xlabel("predicted probability of malignancy")
    axes[1].set_title("score distributions on the test set")
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(paths.OUTPUT_DIR / "roc_test.png", dpi=200, bbox_inches="tight")
    print(f"\nsaved roc_test.png and predictions_test_final.csv")


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--run-test", action="store_true",
                        help="evaluate on the test set; do this once, when everything is final")
    parser.add_argument("--seeds", type=parse_seeds, default=FINAL_SEEDS)
    args = parser.parse_args()

    _, data = load_data(with_boxes=False)
    threshold, val_metrics = choose_threshold(data[data["split"] == "val"], args.seeds)

    if args.run_test:
        evaluate_test(data[data["split"] == "test"], args.seeds, threshold, val_metrics)
    else:
        print("\n" + "=" * 68)
        print("TEST NOT RUN (pass --run-test). Before running it, make sure the")
        print("architecture, ensemble, threshold and split are final.")
        print("=" * 68)


if __name__ == "__main__":
    main()
