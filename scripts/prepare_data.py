"""Build the manifest, the grouped split and the lesion boxes, and run all checks.

    python scripts/prepare_data.py

On first run (no data/meta/manifest.csv or data/meta/split.csv) the computed
files are written there; commit them. Later runs compare against them.
"""

import pandas as pd

from busclf.cli import load_data


def main():
    manifest, data = load_data()

    print()
    print(pd.crosstab(manifest["source"], manifest["label"], margins=True))
    grouped = manifest.groupby("group")
    print(f"\ngroups: {grouped.ngroups}")
    print(f"groups spanning several sources: {(grouped['source'].nunique() > 1).sum()}")
    print(f"groups with more than one known patient: "
          f"{(grouped['patient_id'].nunique() > 1).sum()}   (must be 0)")
    print(f"\nbinary task: {len(data)} images")


if __name__ == "__main__":
    main()
