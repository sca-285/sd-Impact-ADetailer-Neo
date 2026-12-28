"""Per-detection sampling values: dynamic denoise, cycle schedule, black patch check.

All three are off (or harmless) by default and set in Settings → Impact ADetailer.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image


def dynamic_denoise(denoise: float, power: float, bbox: Sequence[float], size: tuple[int, int]) -> float:
    """ADetailer's dynamic denoise: `denoise * (1 - box area / image area) ** power`.

    A small box keeps nearly the tab's denoise, a large one gets less. 0 = off;
    1 is linear, 2-4 is the range ADetailer suggests. A negative power works the
    other way round (large boxes get more, never above the tab's value)."""
    if abs(float(power)) < 1e-6:
        return float(denoise)
    w, h = size
    x1, y1, x2, y2 = bbox
    area = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
    frac = min(1.0, area / float(max(1, w * h)))
    base = max(1e-6, 1.0 - frac)
    out = float(denoise) * base ** float(power)
    return float(np.clip(out, 0.0, float(denoise)))


def cycle_values(denoise: float, cfg: float, cycles: int, denoise_end: float = 1.0,
                 cfg_end: float = 1.0) -> list[tuple[float, float]]:
    """(denoise, cfg) for each cycle, going in a straight line from the tab's
    values on the first cycle to `denoise * denoise_end` and `cfg * cfg_end` on
    the last (Impact Pack's denoise schedule hook). 1.0 and 1.0 = every cycle the
    same, as before."""
    cycles = max(1, int(cycles))
    out = []
    for c in range(cycles):
        t = c / (cycles - 1) if cycles > 1 else 0.0
        d = denoise * (1.0 + (float(denoise_end) - 1.0) * t)
        g = cfg * (1.0 + (float(cfg_end) - 1.0) * t)
        out.append((float(max(0.0, min(1.0, d))), float(max(1.0, g)) if cfg >= 1.0 else float(g)))
    return out


def is_black_patch(image: Image.Image, mean_thresh: int = 10, var_thresh: int = 5) -> bool:
    """Impact Pack's black patch test: mean and variance (0..1 grey) both at or
    under `thresh / 255`. A VAE that went NaN in fp16, or a safety filter,
    hands back exactly this."""
    a = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    if a.size == 0:
        return False
    if not np.isfinite(a).all():
        return True
    return float(a.mean()) <= mean_thresh / 255.0 and float(a.var()) <= var_thresh / 255.0
