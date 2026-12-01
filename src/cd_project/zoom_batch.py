"""One selector pass, then a single batch of up to sixteen selected regions."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .zoom import overview_inputs, probabilities, router_input, image_tensor
from .zoom_stop import state_input, load_stopping_models


def select_batch(chances: np.ndarray, threshold: float, maximum_zooms: int = 16) -> np.ndarray:
    """Select at most sixteen tiles by descending probability, preserving ties."""
    chances = np.asarray(chances, dtype=np.float64).reshape(16)
    if not 0 <= threshold <= 1 or maximum_zooms not in range(17):
        raise ValueError("Invalid probability threshold or region cap")
    if not np.isfinite(chances).all() or np.any((chances < 0) | (chances > 1)):
        raise ValueError("Expected finite probabilities in [0,1]")
    order = np.argsort(-chances, kind="stable")
    return order[chances[order] >= threshold][:maximum_zooms]


def load_batch_models(
    device,
    config_path=Path("configs/zoom_stopping.json"),
    policy_path=Path("runs/zoom_batch_stopping/policy.json"),
):
    """Restore the detector, selector and matching frozen batched policy."""
    config = json.loads(Path(config_path).read_text())
    detector, selector, source_policy = load_stopping_models(config, device)
    policy = json.loads(Path(policy_path).read_text())
    if policy["router_sha256"] != source_policy["router_sha256"]:
        raise ValueError("Batched policy refers to a different selector")
    return detector, selector, policy


@torch.inference_mode()
def live_batched(detector, selector, a, b, threshold, device, temperature=1.0, maximum_zooms=16):
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    small_a, small_b = overview_inputs(a, b)
    p = probabilities(detector, small_a[None], small_b[None], device)[0]
    base = router_input(small_a.to(device), small_b.to(device), p).half().float()[None]
    visited = torch.zeros(1, 16, dtype=torch.bool, device=device)
    logits, _ = selector(state_input(base, base[:, 6], visited))
    chances = (logits[0] / temperature).sigmoid().cpu().numpy()
    selected = select_batch(chances, threshold, maximum_zooms)
    overview = F.interpolate(
        p[None, None], size=(1024, 1024), mode="bilinear", align_corners=False
    )[0, 0]
    mask = (overview > 0.5).cpu().numpy().astype(np.uint8)
    if len(selected):
        patches_a, patches_b = [], []
        for tile in selected:
            row, col = divmod(int(tile), 4)
            box = (col * 256, row * 256, (col + 1) * 256, (row + 1) * 256)
            patches_a.append(image_tensor(a.crop(box)))
            patches_b.append(image_tensor(b.crop(box)))
        # One detector invocation for every selected fine crop, including K=16.
        fine = probabilities(detector, torch.stack(patches_a), torch.stack(patches_b), device)
        predictions = (fine > 0.5).cpu().numpy().astype(np.uint8)
        for tile, prediction in zip(selected, predictions):
            row, col = divmod(int(tile), 4)
            mask[row * 256 : (row + 1) * 256, col * 256 : (col + 1) * 256] = prediction
    return mask, selected, chances
