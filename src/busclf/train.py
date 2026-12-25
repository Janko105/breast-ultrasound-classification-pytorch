"""Training loop, learning-rate schedule, determinism and prediction."""

import json
import math
import os
import random
import time

# cuBLAS reads this when the CUDA context is created, so set it before any GPU work
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

from . import paths
from .augment import Augmentation, apply_mixup
from .images import load_tensor
from .model import build_model, count_parameters

BATCH_SIZE = 32   # do not change: batch size sets the gradient noise, i.e. regularisation
NUM_EPOCHS = 100  # validation AUC plateaued around epoch 100
WARMUP_EPOCHS = 5
INITIAL_LR = 1e-3
PEAK_LR = 3e-3

BASE_CONFIG = {
    "width": 32, "image_size": 224, "augmentation": "weak", "dropout": 0.4,
    "spatial_dropout": 0.0, "mixup_alpha": 0.0, "weight_decay": 1e-4,
    "separable": False, "crop_margin": None, "num_blocks": 4,
}

# The configuration used for the noise study, leakage study, LOSO and the
# final 8-model ensemble.
FINAL_CONFIG = {"separable": True, "width": 16, "image_size": 128}
FINAL_NAME = "N_image128"


def make_config(changes=None):
    config = dict(BASE_CONFIG)
    config.update(changes or {})
    return config


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_determinism(seed):
    """Fixed seeds and deterministic kernels. Must run before the model is built."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def warmup_cosine(step, steps_per_epoch, num_epochs=NUM_EPOCHS):
    """Learning rate at a given optimizer step.

    Linear warm-up from INITIAL_LR to PEAK_LR over WARMUP_EPOCHS, then cosine
    decay to zero at the end of training. Decaying to zero means no epoch is
    picked by hand, so there is no bias from taking a maximum.

    (The Keras version decayed over num_epochs AFTER the warm-up, so training
    stopped at ~2e-5 instead of exactly zero. Here the schedule ends at zero.)
    """
    warmup_steps = WARMUP_EPOCHS * steps_per_epoch
    total_steps = num_epochs * steps_per_epoch
    if step < warmup_steps:
        return INITIAL_LR + (PEAK_LR - INITIAL_LR) * step / warmup_steps
    progress = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)
    return PEAK_LR * 0.5 * (1 + math.cos(math.pi * progress))


def weighted_bce(logits, targets, class_weights):
    """Binary cross-entropy where each example is weighted by its class.

    Matches Keras' class_weight: the weight is looked up by the rounded label
    (relevant only with MixUp) and the loss is averaged over the batch size.
    """
    weights = class_weights[targets.round().long()]
    return (F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            * weights).mean()


@torch.no_grad()
def predict_logits(model, images, device, batch_size=128):
    model.eval()
    outputs = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            outputs.append(model(batch).float().cpu())
    return torch.cat(outputs).numpy()


def sigmoid(values):
    return 1.0 / (1.0 + np.exp(-values))


def predict_proba(model, table, config, device=None):
    device = device or get_device()
    images = load_tensor(table, config["image_size"], config.get("crop_margin"))
    return sigmoid(predict_logits(model, images, device))


def safe_auc(y_true, scores):
    return roc_auc_score(y_true, scores) if len(np.unique(y_true)) == 2 else float("nan")


def train_model(config, seed, train_df, val_df, num_epochs=NUM_EPOCHS, device=None,
                verbose=False):
    """Train one model. Returns (model, history DataFrame)."""
    device = device or get_device()
    set_determinism(seed)
    generator = torch.Generator().manual_seed(seed)

    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=train_df["y"].values)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    train_images = load_tensor(train_df, config["image_size"], config.get("crop_margin")).to(device)
    train_labels = torch.tensor(train_df["y"].values, dtype=torch.float32, device=device)
    val_images = load_tensor(val_df, config["image_size"], config.get("crop_margin"))
    val_labels = val_df["y"].values

    model = build_model(config).to(device)
    augmentation = Augmentation(config["augmentation"])

    # round up, otherwise the cosine reaches zero before training ends
    steps_per_epoch = math.ceil(len(train_df) / BATCH_SIZE)
    # weight decay keeps weights, and therefore logits, in a sane range;
    # without it val_loss periodically explodes while val_auc stays decent.
    # eps=1e-7 and decay on all parameters match Keras' AdamW.
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, betas=(0.9, 0.999),
                                  eps=1e-7, weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: warmup_cosine(step, steps_per_epoch, num_epochs) / PEAK_LR)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    for epoch in range(num_epochs):
        model.train()
        order = torch.randperm(len(train_df), generator=generator).to(device)
        epoch_loss, seen = 0.0, 0
        train_logits, train_targets = [], []

        for start in range(0, len(order), BATCH_SIZE):
            index = order[start:start + BATCH_SIZE]
            images = augmentation(train_images[index], generator)
            labels = train_labels[index]
            if config["mixup_alpha"] > 0:
                images, labels = apply_mixup(images, labels, config["mixup_alpha"], generator)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
            loss = weighted_bce(logits.float(), labels, class_weights)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_loss += loss.item() * len(index)
            seen += len(index)
            train_logits.append(logits.detach().float().cpu())
            train_targets.append(labels.detach().cpu())

        val_logits = predict_logits(model, val_images, device)
        val_loss = F.binary_cross_entropy_with_logits(
            torch.from_numpy(val_logits), torch.tensor(val_labels, dtype=torch.float32)).item()
        row = {
            "epoch": epoch + 1,
            "loss": epoch_loss / seen,
            "auc": safe_auc((torch.cat(train_targets) >= 0.5).int().numpy(),
                            torch.cat(train_logits).numpy()),
            "val_loss": val_loss,
            "val_auc": safe_auc(val_labels, val_logits),
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        if verbose:
            print(f"  epoch {row['epoch']:3d}  loss {row['loss']:.4f}  auc {row['auc']:.4f}  "
                  f"val_loss {row['val_loss']:.4f}  val_auc {row['val_auc']:.4f}")

    return model, pd.DataFrame(history)


def model_path(name, seed, output_dir=None):
    return (output_dir or paths.OUTPUT_DIR) / f"model_{name}_s{seed}.pt"


def save_model(model, config, path):
    torch.save({"state_dict": model.state_dict(), "config": config}, path)


def load_model(path, device=None):
    device = device or get_device()
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_model(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["config"]


def run_configuration(name, changes, seed, train_df, val_df, num_epochs=NUM_EPOCHS,
                      output_dir=None):
    """Train, save the model, history and validation predictions, return a
    result row. The training and validation sets are PASSED IN, never read
    from global state, so class weights always match the training set given
    (they differ for LOSO)."""
    output_dir = output_dir or paths.ensure_output_dir()
    config = make_config(changes)
    device = get_device()
    start_time = time.time()

    model, history = train_model(config, seed, train_df, val_df, num_epochs, device)

    save_model(model, config, model_path(name, seed, output_dir))
    history.to_csv(output_dir / f"history_{name}_s{seed}.csv", index=False)
    with open(output_dir / f"config_{name}.json", "w") as handle:
        json.dump(config, handle, indent=2)

    probabilities = predict_proba(model, val_df, config, device)
    val_df.assign(p=probabilities)[["rel_path", "source", "y", "p"]].to_csv(
        output_dir / f"predictions_val_{name}_s{seed}.csv", index=False)

    # two different numbers: smoothed over the last 20 epochs, and the AUC of
    # the model that was actually saved. Only val_auc_final is reported,
    # because it describes a model that exists.
    result = {
        "config": name, "seed": seed, "parameters": count_parameters(model),
        "train_size": len(train_df), "val_size": len(val_df),
        "val_auc_smoothed": round(history["val_auc"].tail(20).mean(), 4),
        "val_auc_final": round(safe_auc(val_df["y"].values, probabilities), 4),
        "train_auc": round(history["auc"].iloc[-1], 4),
        "minutes": round((time.time() - start_time) / 60, 1),
    }
    print("  ".join(f"{k}={v}" for k, v in result.items()))
    return result
