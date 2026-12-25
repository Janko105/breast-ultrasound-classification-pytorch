"""Train / validation / test splits, the checks that make them trustworthy,
and the alternative splits used by the experiments (naive, leave-one-source-out,
reduced training set). Also lesion bounding boxes for the cropping variant."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from . import paths

SPLIT_SEED = 42
# BUS-UCLM: 264 images in 36 groups. As a test set it gives a confidence
# interval of about +-22 percentage points, and stratification fails on it.
TRAIN_ONLY_SOURCES = ["BUSUCLM"]
ALL_SOURCES = ["BUSI", "BUSBRA", "BUSUCLM"]


def load_binary_task(manifest, data_root=None):
    """Drop the normal class. Its images stay in the manifest because they are
    needed for duplicate analysis, they are just not used for training."""
    data_root = Path(data_root or paths.DATA_ROOT)
    table = manifest[manifest["label"] != "normal"].copy()
    table["y"] = (table["label"] == "malignant").astype(int)
    table["path"] = [str(data_root / p) for p in table["rel_path"]]
    table["mask"] = [str(data_root / p) if pd.notna(p) else None for p in table["rel_mask"]]
    return table.reset_index(drop=True)


def _assign_folds(pool, splitter, use_groups):
    stratify = pool["source"] + "_" + pool["y"].astype(str)
    fold = np.full(len(pool), -1)
    groups = pool["group"] if use_groups else None
    for fold_index, (_, indices) in enumerate(splitter.split(pool, stratify, groups=groups)):
        fold[indices] = fold_index
    return np.where(fold == 0, "test", np.where(fold == 1, "val", "train"))


def generate_split(table, split_seed=SPLIT_SEED, grouped=True):
    """60/20/20 split stratified by source x class. Sources in
    TRAIN_ONLY_SOURCES go entirely to training.

    Validation is 20%, not 10%, because the decision threshold for the target
    sensitivity is chosen ON it: that is a percentile of the malignant scores,
    which gets noticeably unstable with half as many malignant groups.

    grouped=False gives the naive split used by the leakage experiment:
    identical in every respect except that groups may cross the boundary.
    """
    fixed = table[table["source"].isin(TRAIN_ONLY_SOURCES)].copy()
    pool = table[~table["source"].isin(TRAIN_ONLY_SOURCES)].copy().reset_index(drop=True)
    splitter_class = StratifiedGroupKFold if grouped else StratifiedKFold
    splitter = splitter_class(n_splits=5, shuffle=True, random_state=split_seed)
    pool["split"] = _assign_folds(pool, splitter, use_groups=grouped)
    fixed["split"] = "train"
    return pd.concat([pool, fixed], ignore_index=True)


def load_or_build_split(table, meta_dir=None):
    """Generate the split and compare it with the committed one.

    If data/meta/split.csv does not exist yet, the generated split becomes the
    committed one. If it exists and differs, the committed split is used.
    Correctness is guaranteed by the properties checked in verify_split;
    identity only proves reproducibility.
    """
    meta_dir = Path(meta_dir or paths.META_DIR)
    generated = generate_split(table)
    canonical_path = meta_dir / "split.csv"

    if not canonical_path.exists():
        meta_dir.mkdir(parents=True, exist_ok=True)
        generated[["rel_path", "split"]].to_csv(canonical_path, index=False)
        print(f"no committed split found; wrote {canonical_path} ({len(generated)} images)")
        return table.merge(generated[["rel_path", "split"]], on="rel_path", how="inner")

    canonical = pd.read_csv(canonical_path)[["rel_path", "split"]]
    comparison = canonical.merge(generated[["rel_path", "split"]], on="rel_path",
                                 how="outer", suffixes=("_canonical", "_generated"),
                                 indicator=True)
    only_canonical = int((comparison["_merge"] == "left_only").sum())
    only_generated = int((comparison["_merge"] == "right_only").sum())
    assert only_canonical == 0 and only_generated == 0, (
        f"splits cover different images: only committed {only_canonical}, "
        f"only generated {only_generated}")

    mismatched = int((comparison["split_canonical"] != comparison["split_generated"]).sum())
    if mismatched == 0:
        print(f"generated split is IDENTICAL to the committed one ({len(canonical)} images)")
    else:
        print(f"generated split differs in {mismatched} of {len(canonical)} images "
              f"({mismatched / len(canonical):.1%}); using the COMMITTED split")
        print(pd.crosstab(comparison["split_canonical"], comparison["split_generated"]))
    return table.merge(canonical, on="rel_path", how="inner")


def verify_split(table, max_ratio_gap=0.06):
    """A split without these checks is a split you have no right to trust."""
    print("\nimages per split and source:")
    print(pd.crosstab(table["split"], table["source"], margins=True))
    print("\nshare of malignant:")
    print(table.groupby(["split", "source"])["y"].mean().unstack().round(3))
    print("\ngroups per split:   ", table.groupby("split")["group"].nunique().to_dict())
    print("malignant groups:   ",
          table[table["y"] == 1].groupby("split")["group"].nunique().to_dict())

    # 1. leakage -- the one error you must not miss
    assert table.groupby("group")["split"].nunique().max() == 1, \
        "leakage: the same group is in two splits"

    # 2. train-only sources really are train-only
    for source in TRAIN_ONLY_SOURCES:
        rows = table[table["source"] == source]
        if len(rows):
            assert set(rows["split"]) == {"train"}, f"{source} is not entirely in train"

    # 3. balanced class ratio; this check once caught a test set with 90% malignant
    for source in table["source"].unique():
        if source in TRAIN_ONLY_SOURCES:
            continue
        ratios = table[table["source"] == source].groupby("split")["y"].mean()
        assert ratios.max() - ratios.min() < max_ratio_gap, \
            f"{source}: malignant share differs between splits {ratios.to_dict()}"

    print("\nsplit is valid")


def mark_leaked(table):
    """A validation image has leaked if an image from the same group -- the
    same or almost the same lesion -- is in the training set."""
    train_groups = set(table.loc[table["split"] == "train", "group"])
    table = table.copy()
    table["leaked"] = table["group"].isin(train_groups) & (table["split"] == "val")
    return table


def make_loso_split(table, held_out_source, split_seed=SPLIT_SEED):
    """The held-out source goes entirely to test. Validation is carved out of
    the remaining sources, GROUPED, otherwise leakage comes back in.

    With BUS-BRA held out only ~911 images remain, so the standard 20% would
    give a validation set too small for anything; use 1/8 of more data instead.
    """
    held_out = table[table["source"] == held_out_source].copy()
    remaining = table[table["source"] != held_out_source].copy().reset_index(drop=True)

    n_splits = 5 if len(remaining) > 1500 else 8
    stratify = remaining["source"] + "_" + remaining["y"].astype(str)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=split_seed)
    train_index, val_index = next(splitter.split(remaining, stratify, groups=remaining["group"]))

    held_out["split"] = "test"
    return pd.concat([remaining.iloc[train_index].assign(split="train"),
                      remaining.iloc[val_index].assign(split="val"),
                      held_out], ignore_index=True)


def sample_training_subset(pool, target_size, seed):
    """Pick random GROUPS until the target number of images is reached.
    Sampling groups, not images, keeps duplicates from shrinking the effective
    amount of information in the subset."""
    group_sizes = pool.groupby("group").size()
    shuffled = group_sizes.sample(frac=1.0, random_state=seed)
    kept = shuffled[shuffled.cumsum() <= target_size].index
    return pool[pool["group"].isin(kept)]


# ---------------------------------------------------------------------------
# Lesion boxes
# ---------------------------------------------------------------------------
BOX_COLUMNS = ["y1", "x1", "y2", "x2", "img_h", "img_w"]


def bounding_box_from_mask(mask_path):
    """Smallest rectangle that contains the lesion, plus the image size.

    BUS-UCLM masks are RGB, not binary -- the colour encodes the lesion type.
    convert('L') maps them to grey, so every pixel above zero is lesion.
    """
    mask = np.asarray(Image.open(mask_path).convert("L"))
    height, width = mask.shape
    rows = np.where(mask.max(axis=1) > 0)[0]
    cols = np.where(mask.max(axis=0) > 0)[0]
    if len(rows) == 0 or len(cols) == 0:
        return 0, 0, height, width, height, width  # empty mask -> whole image
    return int(rows[0]), int(cols[0]), int(rows[-1] + 1), int(cols[-1] + 1), height, width


def bounding_box_for_row(row):
    if pd.isna(row["mask"]):
        # without a usable mask the box is the whole image
        width, height = Image.open(row["path"]).size
        return 0, 0, height, width, height, width
    return bounding_box_from_mask(row["mask"])


def attach_lesion_boxes(table, cache_path=None):
    """Add the box columns. Existing ones are dropped first, otherwise a re-run
    would produce y1_x / y1_y and break everything downstream."""
    table = table.drop(columns=[c for c in BOX_COLUMNS if c in table.columns])
    cache_path = Path(cache_path or paths.ensure_output_dir() / "lesion_boxes.csv")

    if cache_path.exists():
        boxes = pd.read_csv(cache_path)
        print(f"loaded {len(boxes)} lesion boxes from {cache_path.name}")
    else:
        boxes = pd.DataFrame(
            [dict(zip(["rel_path"] + BOX_COLUMNS, (row["rel_path"], *bounding_box_for_row(row))))
             for _, row in table.iterrows()])
        boxes.to_csv(cache_path, index=False)
        print(f"computed {len(boxes)} lesion boxes")

    merged = table.merge(boxes, on="rel_path", how="left")
    assert merged[BOX_COLUMNS].notna().all().all(), "some images have no box"

    area = ((merged["y2"] - merged["y1"]) * (merged["x2"] - merged["x1"])
            / (merged["img_h"] * merged["img_w"]))
    print(f"the lesion covers {area.mean():.1%} of the image on average "
          f"(min {area.min():.1%}, max {area.max():.1%}), whole-image boxes: {(area >= 0.999).sum()}")
    return merged


def expand_boxes(table, margin):
    """Grow the lesion box by a fraction of its size on every side. The margin
    is not cosmetic: the posterior acoustic shadow is BELOW the lesion, the
    echogenic halo AROUND it, irregular margins ON its border -- a tight crop
    throws exactly those signs away."""
    y1, x1 = table["y1"].values, table["x1"].values
    y2, x2 = table["y2"].values, table["x2"].values
    height, width = table["img_h"].values, table["img_w"].values
    pad_y = ((y2 - y1) * margin).astype(int)
    pad_x = ((x2 - x1) * margin).astype(int)
    return np.stack([np.maximum(y1 - pad_y, 0), np.maximum(x1 - pad_x, 0),
                     np.minimum(y2 + pad_y, height), np.minimum(x2 + pad_x, width)],
                    axis=1).astype(np.int32)


def prepare_data(data_root=None, meta_dir=None, with_boxes=True):
    """Manifest -> binary task -> split -> checks -> boxes. The single entry
    point every script uses, so they all see exactly the same data."""
    from .manifest import load_or_build_manifest

    manifest = load_or_build_manifest(data_root, meta_dir)
    data = load_binary_task(manifest, data_root)
    data = load_or_build_split(data, meta_dir)
    verify_split(data)
    if with_boxes:
        data = attach_lesion_boxes(data)
    return manifest, data
