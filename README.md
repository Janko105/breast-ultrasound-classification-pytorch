# Benign vs. malignant breast lesion classification on ultrasound (PyTorch)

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

From the thesis (Keras implementation). The PyTorch results will be added
here after the experiments are re-run; the data-only findings (leakage share,
groups, split) do not depend on the framework.

### Test set (evaluated once, threshold frozen on validation)

504 images, 166 malignant, 319 independent lesion groups. 95% confidence
intervals from a grouped bootstrap (2,000 resamples of lesions, not images).

| Metric | Value | 95% CI |
|---|---|---|
| **AUC** (8-model ensemble) | **0.880** | 0.838 – 0.916 |
| Sensitivity @ threshold 0.2894 | 0.922 | 0.869 – 0.967 |
| Specificity @ threshold 0.2894 | 0.630 | 0.567 – 0.691 |
| PPV / NPV | 0.550 / 0.943 | |
| AUC on BUS-BRA (373 images, 211 groups) | 0.861 | 0.809 – 0.908 |
| AUC on BUSI (131 images, 108 groups) | 0.932 | 0.884 – 0.970 |

- The threshold targeted 0.90 sensitivity on validation and gave 0.92 on test: it transferred (sensitivity +0.02, specificity +0.03 vs. validation).
- 13 of 166 malignant lesions missed; 125 of 338 benign lesions flagged. At this operating point the model works as a rule-out aid (NPV 0.94), not as a diagnosis.
- On the same 373 BUS-BRA test images, the radiologist's **BI-RADS category alone reaches AUC 0.893**, versus 0.861 for the model. The model does not beat the clinical reference; it reaches a similar range from the image alone.
- All 37 BI-RADS 5 (clearly malignant) cases were classified correctly. Errors concentrate in BI-RADS 2–4 and are mostly false alarms: in BI-RADS 3 ("probably benign", 4 of 88 malignant) only 49% are classified correctly. That is the price of the high-sensitivity threshold.

### Experiments

| | |
|---|---|
| **Data leakage in naive splits** | With a random (non-grouped) split, **44.4% ± 1.8%** of validation images have a near-duplicate of the same lesion in the training set (5 split seeds). Grouped split: 0 / 516. |
| **Seed-to-seed noise** | Validation AUC sd ≈ 0.017 across seeds → with 3 runs per arm only differences ≥ ~0.038 AUC are detectable. Architecture comparisons were interpreted with that threshold. |
| **Ensemble** | 8 independently initialised models: individual val AUC 0.809–0.849, **ensemble val AUC 0.862**. |
| **Operating point** | Threshold chosen on validation for 0.90 target sensitivity, then frozen before the test set was evaluated. |
| **Domain shift** | Leave-one-source-out: holding out BUS-BRA drops external AUC to **~0.60** (internal ~0.85). A data-size control separates the effect of less data from the effect of an unseen source. |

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

Tests (CPU, no dataset needed):

```bash
pip install -e ".[dev]"
pytest
```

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
