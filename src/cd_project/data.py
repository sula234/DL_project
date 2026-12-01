"""Aligned image pairs and synchronized geometric augmentation for LEVIR-CD."""

from pathlib import Path
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode


class ChangeDataset(Dataset):
    """Read prepared RGB pairs and binary masks using the official split lists."""

    def __init__(
        self, root: str | Path, split: str, augment: bool = False, names: list[str] | None = None
    ) -> None:
        self.root = Path(root)
        self.names = (
            names
            if names is not None
            else (self.root / "list" / f"{split}.txt").read_text().splitlines()
        )
        if not self.names:
            raise ValueError(f"Empty split: {split}")
        self.augment = augment

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        name = self.names[index]
        images = []
        for folder in ("A", "B", "label"):
            with Image.open(self.root / folder / name) as image:
                images.append(image.convert("L" if folder == "label" else "RGB"))
        if self.augment:
            if random.random() > 0.5:
                images = [TF.hflip(im) for im in images]
            if random.random() > 0.5:
                images = [TF.vflip(im) for im in images]
            size = round(256 * random.uniform(1, 1.2))
            images = [
                TF.resize(
                    im,
                    [size, size],
                    interpolation=InterpolationMode.NEAREST
                    if i == 2
                    else InterpolationMode.BICUBIC,
                )
                for i, im in enumerate(images)
            ]
            top, left = random.randint(0, size - 256), random.randint(0, size - 256)
            images = [TF.crop(im, top, left, 256, 256) for im in images]
            from PIL import ImageFilter

            blur = ImageFilter.GaussianBlur(random.random())
            images[:2] = [im.filter(blur) for im in images[:2]]
        a, b = [TF.normalize(TF.to_tensor(im), [0.5] * 3, [0.5] * 3) for im in images[:2]]
        target = torch.from_numpy(np.array(images[2], dtype=np.int64))
        if not torch.all((target == 0) | (target == 1)):
            raise ValueError(f"Invalid prepared label: {name}")
        return a, b, target, name
