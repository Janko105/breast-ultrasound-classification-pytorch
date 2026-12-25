"""Train any configuration on the standard split, for architecture comparisons.

    python scripts/train_config.py --name J --set width=32 separable=true image_size=128 \
        --seeds 1000,1001,1002 --experiment architecture

Every --set key=value overrides BASE_CONFIG in busclf/train.py. Results are
appended to results_<experiment>.csv.
"""

import json

from busclf.cli import base_parser, load_data, parse_seeds
from busclf.results import load_results, results_exist, save_results, summarize_results
from busclf.train import run_configuration


def parse_value(text):
    try:
        return json.loads(text.lower() if text.lower() in ("true", "false", "null") else text)
    except json.JSONDecodeError:
        return text


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--name", required=True, help="configuration name used in file names")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--seeds", type=parse_seeds, default=[1000, 1001, 1002])
    parser.add_argument("--experiment", default="architecture")
    args = parser.parse_args()

    changes = dict(item.split("=", 1) for item in args.set)
    changes = {key: parse_value(value) for key, value in changes.items()}
    print(f"configuration {args.name}: {changes}")

    _, data = load_data()
    train_data, val_data = data[data["split"] == "train"], data[data["split"] == "val"]

    rows = (load_results(args.experiment).to_dict("records")
            if results_exist(args.experiment) else [])
    for seed in args.seeds:
        rows.append(run_configuration(args.name, changes, seed, train_data, val_data,
                                      num_epochs=args.epochs))
        save_results(rows, args.experiment)  # saved after every run, an interruption costs one

    print()
    print(summarize_results(args.experiment))


if __name__ == "__main__":
    main()
