"""Image loading and preprocessing.

The whole dataset is small (2,786 images), so every image is decoded and
resized once and kept as one tensor. That replaces tf.data's .cache(): there
is no per-epoch decoding and no DataLoader worker nondeterminism.
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .splits import expand_boxes

_CACHE = {}


def load_grayscale(path):
    """PNG -> float32 array in [0, 1], shape (H, W)."""
    image = Image.open(path)
    if image.mode in ("I;16", "I;16B", "I"):
        array = np.asarray(image, dtype=np.float32)
        return array / (65535.0 if array.max() > 255 else 255.0)
    return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def resize_with_pad(image, size, antialias=False):
    """Resize to fit in size x size keeping the aspect ratio, then pad with
    black, centred. The same behaviour as tf.image.resize_with_pad.

    Not a plain resize: the height/width ratio of a lesion is a diagnostic
    sign ("taller than wide" suggests malignancy) and stretching destroys it.

    antialias=False matches TensorFlow's default, which the thesis used.
    """
    tensor = torch.from_numpy(np.ascontiguousarray(image))[None, None]
    height, width = image.shape
    ratio = max(width / size, height / size)
    new_height = max(1, int(height / ratio))
    new_width = max(1, int(width / ratio))
    resized = F.interpolate(tensor, size=(new_height, new_width), mode="bilinear",
                            align_corners=False, antialias=antialias)
    top = (size - new_height) // 2
    left = (size - new_width) // 2
    padded = torch.zeros((1, 1, size, size), dtype=torch.float32)
    padded[..., top:top + new_height, left:left + new_width] = resized
    return padded[0].clamp_(0.0, 1.0)


def load_tensor(table, image_size, crop_margin=None, antialias=False):
    """All images of a table as one float32 tensor of shape (N, 1, S, S).

    With crop_margin set, each image is first cropped to its lesion box grown
    by that margin (see splits.expand_boxes). Results are cached in-process,
    so repeated runs over the same table (several seeds) decode only once.
    """
    key = (tuple(table["path"]), image_size, crop_margin, antialias)
    if key in _CACHE:
        return _CACHE[key]

    boxes = expand_boxes(table, crop_margin) if crop_margin is not None else None
    images = []
    for index, path in enumerate(table["path"]):
        image = load_grayscale(path)
        if boxes is not None:
            y1, x1, y2, x2 = boxes[index]
            image = image[y1:y2, x1:x2]
        images.append(resize_with_pad(image, image_size, antialias))

    tensor = torch.stack(images)
    _CACHE[key] = tensor
    return tensor


def clear_cache():
    _CACHE.clear()
