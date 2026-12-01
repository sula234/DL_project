"""Export A/B/label/prediction panels for training or validation examples."""

import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageDraw
import torch

from cd_project.data import ChangeDataset
from cd_project.model import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    with (Path(config["data_root"]) / "manifest.csv").open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == args.split]
    if config.get("overfit_samples"):
        assert args.split == "train", "Overfit previews must use the training examples"
        half = config["overfit_samples"] // 2
        names = [r["name"] for r in rows if int(r["changed_pixels"]) > 1000][:half]
        names += [r["name"] for r in rows if int(r["changed_pixels"]) == 0][
            : config["overfit_samples"] - half
        ]
    else:
        names = [r["name"] for r in rows if int(r["changed_pixels"]) > 1000][:6]
        names += [r["name"] for r in rows if int(r["changed_pixels"]) == 0][:2]
    dataset = ChangeDataset(config["data_root"], args.split, names=names)
    canvas = Image.new("RGB", (4 * 256, len(dataset) * 280), "white")
    draw = ImageDraw.Draw(canvas)
    with torch.inference_mode():
        for index in range(len(dataset)):
            a, b, target, name = dataset[index]
            prediction = (
                model(a.unsqueeze(0).to(device), b.unsqueeze(0).to(device)).argmax(1)[0].cpu()
            )
            arrays = [
                ((t * 0.5 + 0.5).permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
                for t in (a, b)
            ]
            arrays += [(t.numpy() * 255).astype(np.uint8) for t in (target, prediction)]
            for col, array in enumerate(arrays):
                canvas.paste(Image.fromarray(array).convert("RGB"), (col * 256, index * 280 + 24))
            draw.text(
                (4, index * 280 + 4), f"{name} | A / B / ground truth / prediction", fill="black"
            )
    output = args.output or args.checkpoint.parent / f"{args.split}_predictions.jpg"
    canvas.save(output)
    print(output)


if __name__ == "__main__":
    main()
