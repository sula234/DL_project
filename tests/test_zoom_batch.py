import numpy as np
from PIL import Image
import torch

from cd_project.zoom_batch import select_batch, live_batched


def test_selection_threshold_and_cap():
    chances = np.linspace(0, 1, 16)
    assert len(select_batch(chances, 0)) == 16
    assert select_batch(chances, 0.5, 3).tolist() == [15, 14, 13]
    assert len(select_batch(np.zeros(16), 0.5)) == 0


class Detector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.batch_sizes = []

    def forward(self, a, b):
        self.batch_sizes.append(len(a))
        logits = torch.zeros(len(a), 2, 256, 256)
        logits[:, 1] = -2 if len(self.batch_sizes) == 1 else 2
        return logits


class Selector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, state):
        self.calls += 1
        return torch.ones(len(state), 16), torch.zeros(len(state), 16)


def test_all_sixteen_are_processed_in_one_batch():
    detector, selector = Detector(), Selector()
    image = Image.new("RGB", (1024, 1024))
    mask, selected, _ = live_batched(detector, selector, image, image, 0.5, torch.device("cpu"))
    assert detector.batch_sizes == [1, 16]
    assert selector.calls == 1
    assert len(selected) == 16
    assert mask.all()


def test_no_region_qualifies_skips_fine_execution():
    detector, selector = Detector(), Selector()
    image = Image.new("RGB", (1024, 1024))
    mask, selected, _ = live_batched(detector, selector, image, image, 1.0, torch.device("cpu"))
    assert detector.batch_sizes == [1]
    assert selector.calls == 1
    assert len(selected) == 0
    assert not mask.any()
