"""Generalisation to an unseen source, and a data-size control. The two are
interpreted together.

    python scripts/run_loso.py --loso       # (A) leave-one-source-out, 9 runs (~2 h)
    python scripts/run_loso.py --control    # (B) data-size control, 3 runs (~40 min)
    python scripts/run_loso.py              # analyse existing results only

(A) One source is held out of training and used only for evaluation. The gap
    between internal and external AUC is the price of moving to an
    institution the model has never seen.
(B) Holding out BUS-BRA shrinks training from 2,018 to ~800 images, so that
    drop cannot be attributed to the domain alone. The control trains on a
    random subset of the same size drawn from ALL sources and evaluates on
    the standard validation set.
"""

from busclf import paths
from busclf.cli import base_parser, load_data
from busclf.results import load_results, results_exist, save_results
from busclf.splits import ALL_SOURCES, make_loso_split, sample_training_subset
from busclf.stats import hanley_standard_error
from busclf.train import (FINAL_CONFIG, load_model, model_path, predict_proba,
                          run_configuration, safe_auc)

LOSO_SEEDS = [1000, 1001, 1002]
CONTROL_SIZE = 747  # what remains for training when BUS-BRA is held out


def describe_loso(data):
    print("leave-one-source-out setups:")
    for source in ALL_SOURCES:
        parts = make_loso_split(data, source)
        counts = parts["split"].value_counts()
        test_part = parts[parts["split"] == "test"]
        print(f"  without {source:8s} train {counts['train']:5d}  val {counts['val']:4d}  "
              f"test {counts['test']:5d}  ({test_part['group'].nunique()} groups, "
              f"{int(test_part['y'].sum())} malignant)")


def run_loso(data, epochs):
    rows = []
    for held_out in ALL_SOURCES:
        parts = make_loso_split(data, held_out)
        train_part = parts[parts["split"] == "train"]
        val_part = parts[parts["split"] == "val"]
        test_part = parts[parts["split"] == "test"]

        for seed in LOSO_SEEDS:
            name = f"loso_without_{held_out}"
            result = run_configuration(name, FINAL_CONFIG, seed, train_part, val_part,
                                       num_epochs=epochs)

            # external evaluation: a source the model has never seen
            model, config = load_model(model_path(name, seed))
            probabilities = predict_proba(model, test_part, config)
            result.update({"held_out": held_out,
                           "external_auc": round(safe_auc(test_part["y"].values, probabilities), 4),
                           "test_groups": int(test_part["group"].nunique())})
            rows.append(result)
            save_results(rows, "loso")

            test_part.assign(p=probabilities)[["rel_path", "source", "y", "p", "group"]].to_csv(
                paths.OUTPUT_DIR / f"predictions_external_{held_out}_s{seed}.csv", index=False)
            print(f"    external AUC on {held_out}: {result['external_auc']:.4f}")


def run_control(data, epochs):
    # the validation set does NOT change -- the same 516 images as everywhere
    # else; only the amount of training data does
    full_train = data[data["split"] == "train"]
    val_part = data[data["split"] == "val"]
    rows = []
    for seed in LOSO_SEEDS:
        subset = sample_training_subset(full_train, CONTROL_SIZE, seed)
        print(f"  control seed {seed}: {len(subset)} images, {subset['y'].mean():.1%} malignant, "
              f"sources { {k: int(v) for k, v in subset['source'].value_counts().items()} }")
        rows.append(run_configuration("small_train", FINAL_CONFIG, seed, subset, val_part,
                                      num_epochs=epochs))
        save_results(rows, "control")


def analyse_loso(data):
    table = load_results("loso")
    print(f"{'held out':10}{'internal':>10}{'external':>10}{'sd':>8}{'gap':>10}"
          f"{'95% CI external':>24}")
    for held_out, group in table.groupby("held_out"):
        internal = group["val_auc_final"].mean()
        external = group["external_auc"].mean()
        # the interval is computed over the independent units of the held-out source
        rows = data[data["source"] == held_out]
        error = hanley_standard_error(external,
                                      rows.loc[rows["y"] == 1, "group"].nunique(),
                                      rows.loc[rows["y"] == 0, "group"].nunique())
        print(f"{held_out:10}{internal:>10.4f}{external:>10.4f}{group['external_auc'].std():>8.4f}"
              f"{external - internal:>+10.4f}"
              f"   [{external - 1.96 * error:.3f}, {external + 1.96 * error:.3f}]")
    print("\nread the rows separately, not as an average:")
    print("  BUSBRA  -- training shrinks to ~800 images, the drop mixes domain and data size")
    print("  BUSUCLM -- 36 independent groups, interval of about +-22 points")
    print("  BUSI    -- 525 groups, the best-measured estimate")


def analyse_control():
    control = load_results("control")["val_auc_final"]
    reference = load_results("noise")["val_auc_final"]
    print(f"\nfull training (n={len(reference)}):          {reference.mean():.4f} +- {reference.std():.4f}")
    print(f"reduced training ({CONTROL_SIZE} images, n={len(control)}): "
          f"{control.mean():.4f} +- {control.std():.4f}")
    print(f"cost of the smaller dataset alone: {control.mean() - reference.mean():+.4f}")
    print("the rest of the drop seen when BUS-BRA is held out can be attributed to the domain")


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--loso", action="store_true", help="run part (A)")
    parser.add_argument("--control", action="store_true", help="run part (B)")
    args = parser.parse_args()

    _, data = load_data(with_boxes=False)
    print()
    describe_loso(data)

    if args.loso:
        run_loso(data, args.epochs)
    if args.control:
        run_control(data, args.epochs)

    if results_exist("loso"):
        print()
        analyse_loso(data)
    if results_exist("control") and results_exist("noise"):
        analyse_control()


if __name__ == "__main__":
    main()
