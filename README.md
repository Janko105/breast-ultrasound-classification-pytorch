# Benign vs. malignant breast lesion classification on ultrasound (PyTorch)

[![tests](https://github.com/Janko105/breast-ultrasound-classification-pytorch/actions/workflows/tests.yml/badge.svg)](https://github.com/Janko105/breast-ultrasound-classification-pytorch/actions/workflows/tests.yml)

A lightweight CNN with depthwise-separable convolutions (**36.8k trainable
parameters**) that classifies breast ultrasound lesions as benign or
malignant, trained on three public datasets (BUSI, BUS-BRA, BUS-UCLM).

The focus is **honest evaluation**: leakage-free splitting, measuring
run-to-run noise before comparing models, a decision threshold frozen before
the test set is touched, and testing generalisation to an unseen data source.

This is a PyTorch re-implementation of my bachelor's thesis code
(Faculty of Technical Sciences Čačak, University of Kragujevac, 2026). The
original TensorFlow/Keras version is in
[Diplomski_rad_klasifikacija_ultrazvuka](https://github.com/Janko105/Diplomski_rad_klasifikacija_ultrazvuka).

## Results

Both implementations use the same committed split (validation 516 images,
test 504). PyTorch results come from one Kaggle run on a Tesla T4.

### Test set (evaluated once, threshold frozen on validation)

504 images, 166 malignant, 319 independent lesion groups, identical for both
implementations. 95% confidence intervals from a grouped bootstrap (2,000
resamples of lesions, not images).

| Metric | Keras (thesis) | PyTorch |
|---|---|---|
| **AUC** (8-model ensemble) | 0.880 [0.838, 0.916] | **0.893** [0.856, 0.927] |
| Threshold (from validation, target sensitivity 0.90) | 0.289 | 0.250 |
| Sensitivity | 0.922 [0.869, 0.967] | 0.922 [0.871, 0.968] |
| Specificity | 0.630 [0.567, 0.691] | 0.592 [0.525, 0.651] |
| PPV / NPV | 0.550 / 0.943 | 0.526 / 0.939 |
| Missed malignant / false alarms | 13 of 166 / 125 of 338 | 13 of 166 / 138 of 338 |
| AUC on BUS-BRA (373 images, 211 groups) | 0.861 [0.809, 0.908] | 0.878 [0.828, 0.921] |
| AUC on BUSI (131 images, 108 groups) | 0.932 [0.884, 0.970] | 0.941 [0.897, 0.976] |
| BI-RADS category alone, same 373 BUS-BRA images | 0.893 | 0.893 |

- **Both implementations agree within their confidence intervals.** The PyTorch ensemble is slightly higher in AUC (+0.013) and trades a little specificity at the same sensitivity; neither difference is outside the intervals.
- **The threshold transfers.** It targeted 0.90 sensitivity on validation and gave 0.92 on test in both versions.
- At this operating point the model is a **rule-out aid** (NPV ≈ 0.94), not a diagnosis: it misses 13 of 166 malignant lesions but flags 40% of benign ones.
- **Clinical reference.** On the same BUS-BRA test images, the radiologist's BI-RADS category alone reaches AUC 0.893; the model reaches 0.861–0.878 from the image alone. It does not beat the radiologist.
- All 37 BI-RADS 5 (clearly malignant) cases are classified correctly. Errors concentrate in BI-RADS 2–4 and are mostly false alarms (BI-RADS 3, "probably benign": 49% correct), the price of the high-sensitivity threshold.

### Validation and experiments: Keras (thesis) vs. PyTorch

| | Keras | PyTorch |
|---|---|---|
| Single model, val AUC (8 seeds) | 0.828 ± 0.017 (0.809–0.849) | 0.833 ± 0.015 (0.811–0.860) |
| 8-model ensemble, val AUC | 0.862 | 0.863 |
| Threshold for 0.90 sensitivity (chosen on validation) | 0.289 | 0.250 |
| Smallest difference detectable with 3 runs per arm | 0.038 | 0.035 |
| Training time per model (T4) | ~5.5 min | ~1.7 min |

- **The port is faithful.** PyTorch minus Keras single-model AUC: +0.005, 95% CI [−0.014, +0.024], p = 0.54, well inside the seed noise.
- **Training is deterministic on the GPU.** The 5 "grouped split" runs of the leakage experiment reproduce the noise-study runs with the same seeds to the 4th decimal.

### Data leakage

- With a naive (non-grouped) split, **44.4% ± 1.8%** of validation images have a near-duplicate of the same lesion in the training set (5 split seeds). Grouped split: 0 / 516.
- That leakage **inflates the reported AUC by +0.023** (naive 0.855 ± 0.011 vs. grouped 0.832 ± 0.014, 5 runs each, 95% CI [+0.002, +0.045], p = 0.04). A naive split makes the same model look better than it is, without any change to the model.
- Inside the naive validation set, leaked images score AUC 0.90 vs. 0.84 for clean ones, even though images from multi-image lesion groups are *harder* (0.79 vs. 0.93 for singletons on the leakage-free model). The inflation comes from memorised lesions, not from easier cases.

### Generalisation to an unseen source (PyTorch, 3 seeds each)

| Held out | Internal val AUC | External AUC | Gap |
|---|---|---|---|
| BUSI (525 groups) | 0.836 | 0.838 | +0.002 |
| BUS-BRA (1,064 groups) | 0.840 | 0.636 | **−0.203** |
| BUS-UCLM (36 groups) | 0.865 | 0.809 | −0.056 |

- Holding out BUS-BRA cuts training to ~800 images. The **data-size control** (training on 747 random images from all sources) costs −0.058 AUC on the standard validation set (0.775 vs. 0.833). Less data explains only part of the −0.20 drop; the rest comes from BUS-BRA being a domain the model has not seen.
- BUSI transfers without loss. BUS-UCLM has only 36 independent groups, so its estimate is wide.
- The Keras version showed the same pattern (BUS-BRA external 0.60, control cost −0.08).

## Method

**Data**
- One manifest over 3,338 images from three sources; the normal class is excluded for the binary task → 2,786 images.
- Near-duplicate detection with perceptual hashing (dHash) plus patient IDs, merged with union-find → 1,723 groups. Two different known patients are never merged.
- Lesion bounding boxes from segmentation masks, for lesion-centred cropping experiments.

**Splitting**
- `StratifiedGroupKFold` 60/20/20, stratified by source × class, grouped by lesion; automatic checks that no group crosses split boundaries and that class ratios match.
- BUS-UCLM is used for training only (36 groups — too few for a reliable test set).
- The manifest and split of the thesis are committed in `data/meta/`, so every run uses exactly the same images in the same splits. This matters: the code regenerates the split identically with scikit-learn 1.6.1, but `StratifiedGroupKFold` assigns folds differently in newer versions (1.9). The scripts always compare and fall back to the committed split.

**Model and training**
- Separable-conv CNN: 4 blocks × (2 × [separable conv → BatchNorm → ReLU] → max-pool), global average pooling, dropout, one logit.
- Domain-aware augmentation on the GPU: horizontal flip only (the acoustic shadow is always below the lesion), black fill instead of reflection, aspect-preserving resize with padding, brightness/contrast jitter for device differences.
- AdamW with weight decay, linear warm-up + cosine decay to zero, class-weighted loss, optional MixUp, mixed precision, deterministic kernels and seeded generators.

**Evaluation**
- Power analysis of seed noise; t-based comparison of configurations.
- 8-model ensemble; threshold chosen on validation only.
- Grouped bootstrap confidence intervals (resampling lesions, not images).
- Leave-one-source-out generalisation with a data-size control.
- Leakage decomposition: the AUC gap between leaked and clean images, corrected for the composition effect measured on a leakage-free model.

## Repository

```
src/busclf/
  manifest.py   loading the 3 datasets, dHash, grouping
  splits.py     grouped / naive / leave-one-source-out splits, checks, lesion boxes
  images.py     decoding, aspect-preserving resize, in-memory cache
  augment.py    batched GPU augmentation and MixUp
  model.py      the CNN
  train.py      training loop, LR schedule, determinism, checkpoints
  stats.py      power analysis, bootstrap, threshold selection
  results.py    results_<experiment>.csv read/write
scripts/
  prepare_data.py   manifest, split and checks (no training)
  train_config.py   train any configuration (architecture comparisons)
  run_noise.py      seed noise + power analysis; trains the 8-model ensemble
  run_leakage.py    grouped vs. naive split
  run_loso.py       leave-one-source-out + data-size control
  evaluate_test.py  threshold on validation, then the one-time test evaluation
  make_figures.py   figures from saved results
notebooks/kaggle.ipynb   runs the scripts on Kaggle
tests/                   unit and smoke tests on synthetic images
```

## Data

The datasets are **not** included because of their terms of use. Download them from the official sources:

- **BUSI** — https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset
- **BUS-BRA** — https://www.kaggle.com/datasets/orvile/bus-bra-a-breast-ultrasound-dataset
- **BUS-UCLM** — https://www.kaggle.com/datasets/orvile/bus-uclm-breast-ultrasound-dataset

Put them under one folder (default `data/raw/`, or set `BUS_DATA_ROOT`):

```
data/raw/BUSI/{benign,malignant,normal}/...
data/raw/BUSBRA/{Images,Masks,bus_data.csv}
data/raw/BUSUCLM/{bus_uclm_separated,<segmentation folder>}
```

On Kaggle, attach them as input datasets; they are found and linked automatically.

## Running

```bash
pip install -e .
python scripts/prepare_data.py                 # manifest + split + checks
python scripts/run_noise.py                    # 8 seeds, ~45 min on a T4
python scripts/run_leakage.py --train          # ~2 h
python scripts/run_loso.py --loso --control    # ~2.5 h
python scripts/evaluate_test.py                # threshold on validation
python scripts/evaluate_test.py --run-test     # once, when everything is final
python scripts/make_figures.py
```

Every script accepts `--epochs N` for a quick check. Outputs go to `outputs/`
(or `/kaggle/working`, or `BUS_OUTPUT_DIR`). Analyses read only from the saved
`results_*.csv` files, so no number is ever typed in by hand.

Tests (CPU, no dataset needed; they also run on every push via GitHub Actions):

```bash
pip install -e ".[dev]"
pytest
```

`requirements-lock.txt` pins the exact library versions of the Kaggle
environment the results come from. With it, a test also checks that the code
regenerates the committed split exactly.

## Differences from the Keras version

- The cosine schedule now really ends at zero (Keras decayed over 100 epochs *after* a 5-epoch warm-up, so training stopped at ~2e-5).
- Rotation, zoom and translation are one affine warp instead of three successive resamplings.
- The validation AUC per epoch is exact (scikit-learn) instead of Keras' 200-threshold approximation.
- A bug in lesion-box computation for images without a usable mask is fixed.
- Kept the same on purpose: architecture and parameter count, Glorot initialisation, BatchNorm momentum/epsilon, AdamW epsilon and decoupled weight decay on all parameters, class-weight semantics, TensorFlow-style resize without antialiasing.

Numbers will not match the thesis to the last digit: initial weights, kernels
and random streams differ between frameworks. That variation is the same kind
of noise the seed study measures.

## License

Code: MIT. The datasets have their own licenses.
