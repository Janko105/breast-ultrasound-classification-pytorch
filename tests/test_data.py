import numpy as np
import pandas as pd
import torch

from busclf.augment import Augmentation, apply_mixup, sample_beta
from busclf.images import load_tensor, resize_with_pad
from busclf.manifest import group_by_hash_and_patient, partitions_match
from busclf.splits import expand_boxes, generate_split, mark_leaked, sample_training_subset


def test_resize_with_pad_keeps_aspect_ratio():
    image = np.ones((50, 100), dtype=np.float32)
    out = resize_with_pad(image, 64)[0]
    assert out.shape == (64, 64)
    rows = (out.sum(dim=1) > 0).sum().item()
    assert rows == 32  # 50x100 -> 32x64, padded top and bottom
    assert out[0].sum() == 0 and out[-1].sum() == 0


def test_grouping_never_joins_two_known_patients():
    same = 0b1010 << 40
    # images 0 and 1 are near-identical but belong to different patients;
    # image 2 has no ID and the same hash; image 3 shares a patient with 0
    hashes = [same, same, same, 12345]
    patients = ["P1", "P2", None, "P1"]
    groups = group_by_hash_and_patient(hashes, patients)
    assert groups[0] != groups[1]
    assert groups[0] == groups[3]


def test_partitions_match_ignores_labels():
    assert partitions_match([0, 0, 5, 5], [9, 9, 1, 1])
    assert not partitions_match([0, 0, 5, 5], [9, 1, 1, 1])


def test_grouped_split_has_no_leakage(synthetic_table):
    table = synthetic_table.drop(columns=["path"])
    split = generate_split(table, grouped=True)
    assert split.groupby("group")["split"].nunique().max() == 1
    assert mark_leaked(split)["leaked"].sum() == 0
    assert set(split["split"]) == {"train", "val", "test"}


def test_subset_samples_whole_groups(synthetic_table):
    subset = sample_training_subset(synthetic_table, 20, seed=0)
    assert len(subset) <= 20
    sizes = synthetic_table.groupby("group").size()
    assert (subset.groupby("group").size() == sizes[subset["group"].unique()]).all()


def test_expand_boxes_stays_inside_image(synthetic_table):
    boxes = expand_boxes(synthetic_table, margin=5.0)
    assert (boxes[:, 0] >= 0).all() and (boxes[:, 1] >= 0).all()
    assert (boxes[:, 2] <= synthetic_table["img_h"].values).all()
    assert (boxes[:, 3] <= synthetic_table["img_w"].values).all()


def test_load_tensor_full_and_cropped(synthetic_table):
    full = load_tensor(synthetic_table, 64)
    cropped = load_tensor(synthetic_table, 64, crop_margin=0.25)
    assert full.shape == cropped.shape == (len(synthetic_table), 1, 64, 64)
    assert 0.0 <= full.min() and full.max() <= 1.0


def test_augmentation_is_reproducible_and_in_range():
    images = torch.rand(8, 1, 32, 32)
    first = Augmentation("strong")(images, torch.Generator().manual_seed(1))
    second = Augmentation("strong")(images, torch.Generator().manual_seed(1))
    assert torch.equal(first, second)
    assert first.min() >= 0 and first.max() <= 1


def test_mixup_mixes_labels_with_image_weight():
    generator = torch.Generator().manual_seed(0)
    images = torch.stack([torch.zeros(1, 4, 4), torch.ones(1, 4, 4)])
    labels = torch.tensor([0.0, 1.0])
    mixed_images, mixed_labels = apply_mixup(images, labels, 0.4, generator)
    # every mixed image's mean equals its mixed label here
    assert torch.allclose(mixed_images.mean(dim=(1, 2, 3)), mixed_labels)


def test_beta_sampler_has_the_right_mean():
    generator = torch.Generator().manual_seed(0)
    samples = [sample_beta(0.4, generator) for _ in range(4000)]
    assert abs(np.mean(samples) - 0.5) < 0.02
    assert all(0 < s < 1 for s in samples)
