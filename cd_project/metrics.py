import torch


def confusion(prediction, target):
    return torch.bincount((2 * target + prediction).reshape(-1), minlength=4).reshape(2, 2)


def scores(matrix):
    tn, fp, fn, tp = matrix.reshape(-1).tolist()
    def divide(a, b):
        return a / b if b else 0.0
    return {"precision": divide(tp, tp + fp), "recall": divide(tp, tp + fn),
            "f1": divide(2 * tp, 2 * tp + fp + fn), "iou": divide(tp, tp + fp + fn),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}
