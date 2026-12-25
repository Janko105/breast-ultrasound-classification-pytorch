"""Synthetic data for tests: small random 'ultrasound' images on disk and a
table shaped like the real binary-task table. No real dataset is needed."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image


@pytest.fixture
def synthetic_table(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for index in range(48):
        y = index % 3 == 0  # about a third malignant, like the real data
        height, width = rng.integers(60, 100), rng.integers(70, 120)
        image = rng.integers(0, 80, (height, width), dtype=np.uint8)
        # a bright blob, larger for malignant, so there is something to learn
        radius = 18 if y else 8
        yy, xx = np.ogrid[:height, :width]
        image[(yy - height // 2) ** 2 + (xx - width // 2) ** 2 < radius ** 2] = 220
        path = tmp_path / f"img_{index:03d}.png"
        Image.fromarray(image).save(path)
        rows.append({
            "path": str(path), "rel_path": path.name, "y": int(y),
            "source": "A" if index % 2 else "B", "group": index // 2,
            "mask": None, "birads": None, "device": None,
            "y1": height // 4, "x1": width // 4, "y2": 3 * height // 4, "x2": 3 * width // 4,
            "img_h": height, "img_w": width,
        })
    return pd.DataFrame(rows)
