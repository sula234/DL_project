"""Pooled binary confusion counts and changed-class segmentation metrics."""

import torch


def confusion(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return a 2x2 matrix with true labels as rows and predictions as columns."""
    return torch.bincount((2 * target + prediction).reshape(-1), minlength=4).reshape(2, 2)


def scores(matrix: torch.Tensor) -> dict[str, float | int]:
    """Compute changed-class precision, recall, F1 and IoU with zero-safe ratios."""
    tn, fp, fn, tp = matrix.reshape(-1).tolist()

    def divide(a, b):
        return a / b if b else 0.0

    return {
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "f1": divide(2 * tp, 2 * tp + fp + fn),
        "iou": divide(tp, tp + fp + fn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
