"""Original LEVIR-CD scenes, read lazily from ZIP without resizing or cropping."""

from pathlib import Path
import random
import zipfile

import numpy as np
from PIL import ImageFilter
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from .zoom import read_scene, scene_names, image_tensor


class FullSceneDataset(Dataset):
    EXPECTED = {"train": 445, "val": 64, "test": 128}

    def __init__(self, root, split, augment=False):
        self.path = Path(root) / f"{split}.zip"
        self.augment = augment
        self._archive = None
        with zipfile.ZipFile(self.path) as archive:
            self.names = scene_names(archive)
        if len(self.names) != self.EXPECTED[split]:
            raise ValueError(f"Unexpected {split} scene count: {len(self.names)}")

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_archive"] = None
        return state

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        if self._archive is None:
            self._archive = zipfile.ZipFile(self.path)
        name = self.names[index]
        a, b, target = read_scene(self._archive, name)
        if self.augment:
            if random.random() < 0.5:
                a, b, target = TF.hflip(a), TF.hflip(b), np.fliplr(target)
            if random.random() < 0.5:
                a, b, target = TF.vflip(a), TF.vflip(b), np.flipud(target)
            blur = ImageFilter.GaussianBlur(random.random())
            a, b = a.filter(blur), b.filter(blur)
        # copy makes reflected arrays contiguous before conversion to torch.
        labels = torch.from_numpy(np.array(target, dtype=np.int64, copy=True))
        return image_tensor(a), image_tensor(b), labels, name

    def __del__(self):
        archive = getattr(self, "_archive", None)
        if archive is not None:
            archive.close()
