"""Loading the three datasets into one manifest, near-duplicate detection
with dHash, and grouping of images that show the same lesion or patient.

A group is the unit of splitting: it never crosses the train/val/test boundary.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import paths

EXPECTED_COUNTS = {"BUSI": 780, "BUSBRA": 1875, "BUSUCLM": 683}


def make_match_key(file_name):
    """Key that pairs an image with its mask.
    'bus_0001-l.png' and 'mask_0001-l.png' both give '0001-l'."""
    return Path(file_name).stem.split("_")[-1]


def _row(path, label, source, patient_id, mask_path, n_masks,
         birads=None, device=None, doppler=None, marks=None):
    return {"path": str(path), "label": label, "source": source,
            "patient_id": patient_id, "mask_path": mask_path, "n_masks": n_masks,
            "birads": birads, "device": device, "doppler": doppler, "marks": marks}


def load_busi(dataset_dir):
    rows = []
    multi_mask_count = 0
    for class_name in ["benign", "malignant", "normal"]:
        class_dir = dataset_dir / class_name
        for image_path in sorted(class_dir.glob("*.png")):
            if "_mask" in image_path.stem:
                continue
            mask_paths = sorted(class_dir.glob(image_path.stem + "_mask*.png"))
            multi_mask_count += len(mask_paths) > 1
            rows.append(_row(image_path, class_name, "BUSI",
                             patient_id=None,  # BUSI has no patient information
                             mask_path=str(mask_paths[0]) if mask_paths else None,
                             n_masks=len(mask_paths)))

    table = pd.DataFrame(rows)
    assert len(table) == EXPECTED_COUNTS["BUSI"], f"BUSI: expected 780, got {len(table)}"
    if multi_mask_count:
        print(f"  warning: {multi_mask_count} BUSI images have more than one mask; "
              f"the first is used, so a crop may miss a second lesion")
    return table


def load_busbra(dataset_dir):
    info = pd.read_csv(dataset_dir / "bus_data.csv")
    mask_by_key = {make_match_key(p.name): str(p)
                   for p in (dataset_dir / "Masks").glob("*.png")}

    rows = []
    for _, record in info.iterrows():
        key = make_match_key(str(record["ID"]))
        rows.append(_row(
            dataset_dir / "Images" / (str(record["ID"]) + ".png"),
            str(record["Pathology"]).strip().lower(), "BUSBRA",
            # bus_0001-l and bus_0001-r are the SAME case seen from two angles
            patient_id="BUSBRA_" + str(record["Case"]),
            mask_path=mask_by_key.get(key), n_masks=int(key in mask_by_key),
            birads=record["BIRADS"], device=record["Device"]))

    table = pd.DataFrame(rows)
    assert len(table) == EXPECTED_COUNTS["BUSBRA"], f"BUS-BRA: expected 1875, got {len(table)}"
    assert table["patient_id"].nunique() == 1064, "BUS-BRA: number of cases is not 1064"
    # the dataset is fully segmented; .get() would silently return None and the
    # crop would later get a row without a box
    assert table["n_masks"].sum() == len(table), \
        f"BUS-BRA: {len(table) - int(table['n_masks'].sum())} rows without a mask"
    return table


def find_segmentation_dir(dataset_dir, labels_dir_name):
    """iterdir() has no guaranteed order, so the choice must not depend on it."""
    candidates = sorted(p for p in dataset_dir.iterdir()
                        if p.is_dir() and p.name != labels_dir_name)
    assert len(candidates) == 1, (
        f"BUS-UCLM: expected exactly one segmentation folder, found "
        f"{len(candidates)}: {[p.name for p in candidates]}")
    return candidates[0]


def load_busuclm(dataset_dir):
    labels_dir = dataset_dir / "bus_uclm_separated"
    segmentation_dir = find_segmentation_dir(dataset_dir, labels_dir.name)

    mask_by_name = {}
    for candidate in segmentation_dir.rglob("*"):
        if candidate.is_dir() and "mask" in candidate.name.lower():
            for mask_path in candidate.glob("*.png"):
                mask_by_name[mask_path.name] = str(mask_path)

    # INFO.csv is semicolon-separated; Marks describes annotations burned INTO the image
    info = None
    info_paths = sorted(segmentation_dir.rglob("INFO.csv"))
    if info_paths:
        info = pd.read_csv(info_paths[0], sep=";")
        info["Image"] = info["Image"].astype(str).str.strip()
        info = info.set_index("Image")

    rows = []
    for folder_name, label in [("benign", "benign"),
                               ("malign", "malignant"),  # the folder is called 'malign'
                               ("normal", "normal")]:
        for image_path in sorted((labels_dir / folder_name).glob("*.png")):
            meta = (info.loc[image_path.name]
                    if info is not None and image_path.name in info.index else None)
            rows.append(_row(
                image_path, label, "BUSUCLM",
                # the prefix before the underscore identifies the patient
                patient_id="UCLM_" + image_path.stem.split("_")[0],
                mask_path=mask_by_name.get(image_path.name),
                n_masks=int(image_path.name in mask_by_name),
                device="Siemens ACUSON S2000",
                doppler=None if meta is None else meta.get("Doppler"),
                marks=None if meta is None else meta.get("Marks")))

    table = pd.DataFrame(rows)
    assert len(table) == EXPECTED_COUNTS["BUSUCLM"], f"BUS-UCLM: expected 683, got {len(table)}"

    # 13 images of patient HESN have masks of a fixed 856x606 size while the
    # images themselves were cropped differently. The masks were not cropped
    # with the images, so their coordinates do not match the content. This is
    # an error in the dataset; the masks are dropped, the images are kept.
    invalid_mask = [index for index, row in table.iterrows()
                    if pd.notna(row["mask_path"])
                    and Image.open(row["path"]).size != Image.open(row["mask_path"]).size]
    if invalid_mask:
        print(f"  BUS-UCLM: {len(invalid_mask)} images have a mask of the wrong size; "
              f"the mask is dropped (the image stays in the classification task)")
        table.loc[invalid_mask, "mask_path"] = None
        table.loc[invalid_mask, "n_masks"] = 0
    return table


# ---------------------------------------------------------------------------
# Perceptual hashing and grouping
# ---------------------------------------------------------------------------
def compute_dhash(image_path, size=8):
    """Compress the image into 64 bits: for each pixel, whether it is brighter
    than its right neighbour. Survives resizing, compression and brightness
    changes because it keeps relations, not absolute values."""
    image = Image.open(image_path).convert("L").resize((size + 1, size), Image.LANCZOS)
    pixels = np.asarray(image, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int("".join("1" if bit else "0" for bit in bits), 2)


# number of set bits in every byte, for fast all-pairs Hamming distances
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def group_by_hash_and_patient(hashes, patient_ids, max_distance=4):
    """Union-find over images. Two images join the same group when their dHash
    distance is <= max_distance, or when they share a known patient ID. Two
    DIFFERENT known patients never end up in the same group: dHash is a guess,
    the patient ID is a fact.

    Returns the root index of every image's group. The loop runs in increasing
    index order, so the result is deterministic.
    """
    n = len(hashes)
    packed = np.array(hashes, dtype=">u8").view(np.uint8).reshape(n, 8)
    parent = list(range(n))
    component_patient = {
        i: None if patient_ids[i] is None or pd.isna(patient_ids[i]) else patient_ids[i]
        for i in range(n)}

    def find_root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def try_merge(index_a, index_b):
        # the check is on the component root, not on the pair, otherwise the
        # path A -> image without ID -> B would go unnoticed
        root_a, root_b = find_root(index_a), find_root(index_b)
        if root_a == root_b:
            return
        patient_a, patient_b = component_patient[root_a], component_patient[root_b]
        if patient_a is not None and patient_b is not None and patient_a != patient_b:
            return
        new_root, old_root = min(root_a, root_b), max(root_a, root_b)
        parent[old_root] = new_root
        component_patient[new_root] = patient_a if patient_a is not None else patient_b

    for i in range(n - 1):
        distances = _POPCOUNT[np.bitwise_xor(packed[i + 1:], packed[i])].sum(axis=1)
        for offset in np.nonzero(distances <= max_distance)[0]:
            try_merge(i, i + 1 + int(offset))

    # all images of one patient go into one group, regardless of the hash
    first_index_of_patient = {}
    for index, patient_id in enumerate(patient_ids):
        if patient_id is None or pd.isna(patient_id):
            continue
        if patient_id in first_index_of_patient:
            try_merge(index, first_index_of_patient[patient_id])
        else:
            first_index_of_patient[patient_id] = index

    return [find_root(index) for index in range(n)]


def assign_groups(table, max_distance=4):
    print(f"computing dHash for {len(table)} images...")
    hashes = [compute_dhash(p) for p in table["path"]]
    return group_by_hash_and_patient(hashes, table["patient_id"].values, max_distance)


def check_mask_dimensions(table):
    """Boxes come from the mask and are applied to the image, so a size
    mismatch gives a wrong crop. Checks all images: Image.open().size reads
    only the header."""
    rows = table.dropna(subset=["mask_path"])
    mismatched = [row["path"] for _, row in rows.iterrows()
                  if Image.open(row["path"]).size != Image.open(row["mask_path"]).size]
    assert not mismatched, f"{len(mismatched)} images have a mask of a different size, e.g. {mismatched[:5]}"
    print(f"  mask and image sizes match (all {len(rows)} images)")


def partitions_match(left_groups, right_groups):
    """Group IDs are arbitrary, so compare the PARTITION, not the labels: every
    left group must map to exactly one right group and vice versa."""
    frame = pd.DataFrame({"left": list(left_groups), "right": list(right_groups)})
    return (frame.groupby("left")["right"].nunique().max() == 1
            and frame.groupby("right")["left"].nunique().max() == 1)


def compute_manifest(data_root=None):
    data_root = Path(data_root or paths.DATA_ROOT)
    table = pd.concat([load_busi(data_root / "BUSI"),
                       load_busbra(data_root / "BUSBRA"),
                       load_busuclm(data_root / "BUSUCLM")], ignore_index=True)
    check_mask_dimensions(table)
    table["group"] = assign_groups(table)
    table["rel_path"] = [Path(p).relative_to(data_root).as_posix() for p in table["path"]]
    table["rel_mask"] = [Path(p).relative_to(data_root).as_posix() if pd.notna(p) else None
                         for p in table["mask_path"]]
    return table.drop(columns=["path", "mask_path"])


def load_or_build_manifest(data_root=None, meta_dir=None):
    """Always recompute, then compare with the committed manifest.

    If data/meta/manifest.csv does not exist yet, the computed one becomes the
    canonical manifest. If it exists and the grouping differs, the committed
    one is used, because all reported results are tied to it.
    """
    meta_dir = Path(meta_dir or paths.META_DIR)
    computed = compute_manifest(data_root)
    canonical_path = meta_dir / "manifest.csv"

    if not canonical_path.exists():
        meta_dir.mkdir(parents=True, exist_ok=True)
        computed.to_csv(canonical_path, index=False)
        print(f"no committed manifest found; wrote {canonical_path} ({len(computed)} images)")
        return computed

    canonical = pd.read_csv(canonical_path)
    comparison = canonical[["rel_path", "group"]].merge(
        computed[["rel_path", "group"]], on="rel_path", how="outer",
        suffixes=("_canonical", "_computed"), indicator=True)
    only_canonical = int((comparison["_merge"] == "left_only").sum())
    only_computed = int((comparison["_merge"] == "right_only").sum())
    assert only_canonical == 0 and only_computed == 0, (
        f"manifests cover different images: only committed {only_canonical}, "
        f"only computed {only_computed}")

    if partitions_match(comparison["group_canonical"], comparison["group_computed"]):
        print(f"computed grouping matches the committed manifest ({len(canonical)} images)")
    else:
        differing = int((comparison.groupby("group_canonical")["group_computed"]
                         .nunique() > 1).sum())
        print(f"grouping does NOT match: {differing} committed groups split apart")
        print("  -> using the COMMITTED manifest, all reported results are tied to it")
        computed.to_csv(paths.ensure_output_dir() / "manifest_regenerated.csv", index=False)

    # Groups come from the committed manifest; masks come from the current
    # code. The thesis-era manifest still lists the 13 BUS-UCLM masks of the
    # wrong size, which would give wrong lesion crops.
    computed_mask = dict(zip(computed["rel_path"], computed["rel_mask"]))
    new_mask = canonical["rel_path"].map(computed_mask)
    changed = int((new_mask.fillna("") != canonical["rel_mask"].fillna("")).sum())
    if changed:
        print(f"  {changed} mask paths taken from the current code instead of the committed manifest")
    canonical = canonical.assign(rel_mask=new_mask)
    return canonical
