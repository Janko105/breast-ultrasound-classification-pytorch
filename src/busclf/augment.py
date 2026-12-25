"""Domain-aware augmentation and MixUp, applied to whole batches on the GPU.

Mirrors the Keras pipeline of the thesis:
    RandomFlip("horizontal") -> RandomRotation -> RandomZoom ->
    RandomTranslation -> RandomBrightness -> RandomContrast -> clip to [0, 1]

Rotation, zoom and translation are combined into a single affine warp, so the
image is resampled once instead of three times.

All random numbers come from a seeded CPU torch.Generator, so a run is
reproducible regardless of the device.
"""

import math

import torch
import torch.nn.functional as F

# rotation is a fraction of a full turn (Keras convention): 0.03 -> +-10.8 degrees
STRENGTHS = {
    "weak": {"rotation": 0.03, "zoom": 0.10, "shift": 0.05, "brightness": 0.15, "contrast": 0.15},
    "strong": {"rotation": 0.08, "zoom": 0.20, "shift": 0.12, "brightness": 0.30, "contrast": 0.30},
}


def _uniform(n, low, high, generator):
    return low + (high - low) * torch.rand(n, generator=generator)


class Augmentation:
    """No vertical flip at any strength: the posterior acoustic shadow is
    always below the lesion and skin and gel are at the top of the image, so a
    vertically flipped image is anatomically impossible.

    Empty areas are filled with black, not reflected: a black border is
    natural in ultrasound (edge of the sector), while reflection would invent
    tissue that does not exist.
    """

    def __init__(self, strength="weak"):
        self.params = STRENGTHS[strength]

    @torch.no_grad()
    def __call__(self, images, generator):
        n = images.shape[0]
        device = images.device
        p = self.params

        flip = torch.rand(n, generator=generator) < 0.5
        angle = _uniform(n, -p["rotation"], p["rotation"], generator) * 2 * math.pi
        zoom = _uniform(n, 1 - p["zoom"], 1 + p["zoom"], generator)
        # normalized coordinates span [-1, 1], so a shift of fraction f is 2f
        shift_x = _uniform(n, -p["shift"], p["shift"], generator) * 2
        shift_y = _uniform(n, -p["shift"], p["shift"], generator) * 2
        # gain and contrast differ between devices; that is what we want robustness to
        brightness = _uniform(n, -p["brightness"], p["brightness"], generator)
        contrast = _uniform(n, 1 - p["contrast"], 1 + p["contrast"], generator)

        images = torch.where(flip.to(device)[:, None, None, None], images.flip(-1), images)

        # affine_grid maps output to input coordinates; zoom > 1 samples a
        # larger area, i.e. zooms out, exactly like Keras' RandomZoom
        cos, sin = torch.cos(angle) * zoom, torch.sin(angle) * zoom
        theta = torch.stack([torch.stack([cos, -sin, shift_x], dim=1),
                             torch.stack([sin, cos, shift_y], dim=1)], dim=1)
        grid = F.affine_grid(theta.to(device, images.dtype), list(images.shape),
                             align_corners=False)
        images = F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros",
                               align_corners=False)

        images = images + brightness.to(device, images.dtype)[:, None, None, None]
        images = images.clamp(0.0, 1.0)
        mean = images.mean(dim=(2, 3), keepdim=True)
        images = (images - mean) * contrast.to(device, images.dtype)[:, None, None, None] + mean
        return images.clamp(0.0, 1.0)


def sample_beta(alpha, generator):
    """Beta(alpha, alpha) with Johnk's algorithm.

    torch.distributions.Beta cannot take a generator, so it would break
    reproducibility. Johnk's method needs only uniforms and is exact; it is
    efficient for the small alphas used by MixUp (0.1 - 0.4).
    """
    while True:
        u, v = torch.rand(2, generator=generator, dtype=torch.float64)
        x, y = u ** (1.0 / alpha), v ** (1.0 / alpha)
        if x + y <= 1.0 and x + y > 0:
            return float(x / (x + y))


def apply_mixup(images, labels, alpha, generator):
    """Blend pairs of images and their labels with the same weight, so the
    model never sees a clean example it could memorise."""
    weight = sample_beta(alpha, generator)
    order = torch.randperm(images.shape[0], generator=generator).to(images.device)
    return (weight * images + (1 - weight) * images[order],
            weight * labels + (1 - weight) * labels[order])
