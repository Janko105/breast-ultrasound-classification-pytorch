"""Seed-to-seed noise of the final configuration, and the power analysis
that follows from it. The 8 models trained here are also the final ensemble.

    python scripts/run_noise.py            # train 8 seeds (~45 min on a T4) and analyse
    python scripts/run_noise.py --analyse  # analyse existing results only
"""

from busclf.cli import base_parser, load_data, parse_seeds
from busclf.results import load_results, results_exist, save_results
from busclf.stats import detectable_difference, runs_needed
from busclf.train import FINAL_CONFIG, FINAL_NAME, run_configuration

NOISE_SEEDS = [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007]


def analyse_noise():
    table = load_results("noise")
    assert len(table) >= 3, f"need at least three runs, have {len(table)}"
    print(table[["seed", "val_auc_final", "val_auc_smoothed", "train_auc", "minutes"]]
          .to_string(index=False))

    for label, column in [("AUC of the saved model (val_auc_final)", "val_auc_final"),
                          ("mean of the last 20 epochs (val_auc_smoothed)", "val_auc_smoothed")]:
        values = table[column].values
        sd = values.std(ddof=1)
        print(f"\n{label}")
        print(f"  mean {values.mean():.4f}   sd {sd:.4f}   range {values.max() - values.min():.4f}")
        for difference in [0.02, 0.03, 0.05]:
            print(f"  to detect {difference:.2f} with 80% power: "
                  f"{runs_needed(sd, difference)} runs per arm")
        print(f"  three runs per arm detect only differences >= "
              f"{detectable_difference(sd, 3):.4f}")
    return table


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--analyse", action="store_true", help="skip training")
    parser.add_argument("--seeds", type=parse_seeds, default=NOISE_SEEDS)
    args = parser.parse_args()

    if not args.analyse:
        _, data = load_data()
        train_data, val_data = data[data["split"] == "train"], data[data["split"] == "val"]
        rows = []
        for seed in args.seeds:
            rows.append(run_configuration(FINAL_NAME, FINAL_CONFIG, seed, train_data, val_data,
                                          num_epochs=args.epochs))
            save_results(rows, "noise")

    if results_exist("noise"):
        print()
        analyse_noise()


if __name__ == "__main__":
    main()
