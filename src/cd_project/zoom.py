"""Geometry and selection primitives shared by offline evaluation and live zoom."""

import io
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


def to_tiles(array, size=256):
    height, width = array.shape[:2]
    if (height, width) != (4 * size, 4 * size):
        raise ValueError(f"Expected square 4x4 tile grid, got {array.shape}")
    trailing = array.shape[2:]
    shaped = array.reshape(4, size, 4, size, *trailing)
    axes = (0, 2, 1, 3, *range(4, shaped.ndim))
    return shaped.transpose(axes).reshape(16, size, size, *trailing)


def from_tiles(tiles):
    _, height, width, *trailing = tiles.shape
    shaped = tiles.reshape(4, 4, height, width, *trailing)
    axes = (0, 2, 1, 3, *range(4, shaped.ndim))
    return shaped.transpose(axes).reshape(4 * height, 4 * width, *trailing)


def confusion_by_tile(prediction, target):
    predictions, targets = to_tiles(prediction), to_tiles(target)
    return np.stack(
        [
            np.bincount((2 * truth.astype(np.int64) + pred.astype(np.int64)).ravel(), minlength=4)
            for pred, truth in zip(predictions, targets)
        ]
    )


def matrix_scores(counts):
    tn, fp, fn, tp = np.asarray(counts).reshape(-1).tolist()

    def ratio(a, b):
        return a / b if b else 0.0

    return {
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "iou": ratio(tp, tp + fp + fn),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def utility(coarse_counts, fine_counts, reference_f1):
    delta = np.asarray(fine_counts, dtype=np.float64) - np.asarray(coarse_counts)
    return ((2 - reference_f1) * delta[..., 3] - reference_f1 * delta[..., 1]) / (256 * 256) * 100


def order_regions(region_scores):
    values = np.asarray(region_scores).reshape(16)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite region scores")
    return np.argsort(-values, kind="stable")


def selected_counts(coarse_counts, fine_counts, order, budget):
    if budget not in range(17) or sorted(np.asarray(order).tolist()) != list(range(16)):
        raise ValueError("Invalid budget or permutation")
    chosen = np.asarray(order)[:budget]
    return np.asarray(coarse_counts).sum(0) + (np.asarray(fine_counts) - coarse_counts)[chosen].sum(
        0
    )


def scene_names(archive):
    return sorted(
        Path(entry).name
        for entry in archive.namelist()
        if Path(entry).parent.name == "A" and Path(entry).suffix.lower() == ".png"
    )


def read_scene(archive, name):
    images = []
    for folder in ("A", "B", "label"):
        with Image.open(io.BytesIO(archive.read(f"{folder}/{name}"))) as im:
            images.append(im.convert("L" if folder == "label" else "RGB"))
    if any(im.size != (1024, 1024) for im in images):
        raise ValueError(name)
    target = np.asarray(images[2])
    threshold = 1 if target.max() <= 1 else 128
    return images[0], images[1], (target >= threshold).astype(np.uint8)


def image_tensor(image):
    array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return torch.from_numpy(array.copy()) * 2 - 1


def overview_inputs(a, b):
    small_a = a.resize((256, 256), Image.Resampling.BICUBIC)
    small_b = b.resize((256, 256), Image.Resampling.BICUBIC)
    return image_tensor(small_a), image_tensor(small_b)


@torch.inference_mode()
def probabilities(model, a, b, device):
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        logits = model(a.to(device), b.to(device))
    return logits.float().softmax(1)[:, 1]


def router_input(a, b, probability):
    p = probability.clamp(1e-6, 1 - 1e-6)
    entropy = -(p * p.log() + (1 - p) * (1 - p).log())
    return torch.cat([a, b, p.unsqueeze(0), entropy.unsqueeze(0)], dim=0)


class ZoomRouter(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        channels = 8
        for width in (16, 32, 48, 64):
            blocks += [
                nn.Conv2d(channels, width, 3, stride=2, padding=1),
                nn.GroupNorm(4, width),
                nn.GELU(),
            ]
            channels = width
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.head = nn.Conv2d(64, 1, 1)

    def forward(self, inputs):
        return self.head(self.pool(self.features(inputs))).flatten(1)


FIXED_ORDER = np.array([0, 10, 3, 12, 5, 15, 6, 9, 1, 11, 2, 13, 4, 14, 7, 8])


def heuristic_scores(inputs, channel):
    return inputs[channel].astype(np.float32).reshape(4, 64, 4, 64).mean(axis=(1, 3)).reshape(16)


@torch.inference_mode()
def full_predict(detector, a, b, device, batch_size=8):
    if batch_size not in range(1, 17):
        raise ValueError("Fine batch size must be between 1 and 16")
    predictions = []
    for first in range(0, 16, batch_size):
        tensors_a, tensors_b = [], []
        for tile in range(first, min(first + batch_size, 16)):
            row, col = divmod(tile, 4)
            box = (col * 256, row * 256, (col + 1) * 256, (row + 1) * 256)
            tensors_a.append(image_tensor(a.crop(box)))
            tensors_b.append(image_tensor(b.crop(box)))
        p = probabilities(detector, torch.stack(tensors_a), torch.stack(tensors_b), device)
        predictions.extend((p > 0.5).cpu().numpy().astype(np.uint8))
    return from_tiles(np.stack(predictions))


@torch.inference_mode()
def live_predict(detector, router, a, b, budget, device, strategy="learned"):
    """Run only an overview and the selected fine tiles; no oracle/cache access."""
    if budget not in range(17):
        raise ValueError(budget)
    small_a, small_b = overview_inputs(a, b)
    p = probabilities(detector, small_a.unsqueeze(0), small_b.unsqueeze(0), device)[0]
    inputs = router_input(small_a.to(device), small_b.to(device), p).half().float()
    if strategy == "learned":
        ranking = router(inputs.unsqueeze(0))[0].cpu().numpy()
    elif strategy == "uncertainty":
        ranking = heuristic_scores(inputs.cpu().numpy(), 7)
    elif strategy == "change_probability":
        ranking = heuristic_scores(inputs.cpu().numpy(), 6)
    else:
        raise ValueError(strategy)
    order = order_regions(ranking)
    overview = F.interpolate(
        p[None, None], size=(1024, 1024), mode="bilinear", align_corners=False
    )[0, 0]
    prediction = (overview > 0.5).cpu().numpy().astype(np.uint8)
    selected = order[:budget]
    if budget:
        patches_a, patches_b = [], []
        for tile in selected:
            row, col = divmod(int(tile), 4)
            box = (col * 256, row * 256, (col + 1) * 256, (row + 1) * 256)
            patches_a.append(image_tensor(a.crop(box)))
            patches_b.append(image_tensor(b.crop(box)))
        for start in range(0, budget, 8):
            fine = probabilities(
                detector,
                torch.stack(patches_a[start : start + 8]),
                torch.stack(patches_b[start : start + 8]),
                device,
            )
            for tile, probability in zip(selected[start : start + 8], fine):
                row, col = divmod(int(tile), 4)
                prediction[row * 256 : (row + 1) * 256, col * 256 : (col + 1) * 256] = (
                    (probability > 0.5).cpu().numpy()
                )
    return prediction, order
