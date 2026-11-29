import torch
from PIL import Image
import numpy as np

from cd_project.data import ChangeDataset
from cd_project.metrics import confusion, scores


def test_change_metrics():
    target = torch.tensor([[0, 0], [1, 1]])
    predicted = torch.tensor([[0, 1], [0, 1]])
    result = scores(confusion(predicted, target))
    assert result["f1"] == 0.5
    assert result["iou"] == 1 / 3
    assert result["precision"] == result["recall"] == 0.5
    assert scores(torch.zeros((2, 2), dtype=torch.int64))["f1"] == 0


def test_geometric_augmentation_preserves_alignment(tmp_path):
    for folder in ("A", "B", "label", "list"):
        (tmp_path / folder).mkdir()
    mask = np.zeros((256, 256), np.uint8)
    mask[40:170, 70:210] = 1
    rgb = np.repeat((mask * 255)[..., None], 3, axis=2)
    for folder in ("A", "B"):
        Image.fromarray(rgb).save(tmp_path / folder / "example.png")
    Image.fromarray(mask).save(tmp_path / "label" / "example.png")
    (tmp_path / "list" / "train.txt").write_text("example.png\n")
    dataset = ChangeDataset(tmp_path, "train", augment=True)
    for _ in range(8):
        a, b, target, _ = dataset[0]
        assert a.shape == b.shape == (3, 256, 256)
        assert target.dtype == torch.int64
        assert torch.equal(a, b)
        # Blur/resizing affects boundaries; interior geometry must still match.
        mismatch = ((a[0] > 0) != target.bool()).float().mean()
        assert mismatch < 0.01
