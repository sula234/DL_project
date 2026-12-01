"""Cache frozen coarse/fine outcomes; router inputs contain overview data only."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

from .model import build_model
from .zoom import (
    confusion_by_tile,
    image_tensor,
    overview_inputs,
    probabilities,
    read_scene,
    router_input,
    scene_names,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/adaptive_zoom.json"))
    parser.add_argument(
        "--splits", nargs="+", choices=["train", "val", "test"], default=["train", "val"]
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cache-root", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root = args.cache_root or Path(config["cache_root"])
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(config["checkpoint"], map_location="cpu", weights_only=False)
    model = build_model(checkpoint["config"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    fingerprint = hashlib.sha256(Path(config["checkpoint"]).read_bytes()).hexdigest()
    provenance = {
        "cache_version": config["cache_version"],
        "checkpoint_sha256": fingerprint,
        "overview": "bicubic RGB 1024->256; bilinear probability 256->1024",
        "mask_threshold": 128,
        "amp": device.type == "cuda",
    }
    root.mkdir(parents=True, exist_ok=True)
    metadata = root / "provenance.json"
    if metadata.exists() and json.loads(metadata.read_text()) != provenance:
        raise ValueError("Cache provenance does not match this experiment")
    metadata.write_text(json.dumps(provenance, indent=2))
    for split in args.splits:
        folder = root / split
        folder.mkdir(exist_ok=True)
        with zipfile.ZipFile(f"data/archives/{split}.zip") as archive:
            names = scene_names(archive)
            if args.limit:
                names = names[: args.limit]
            for index, name in enumerate(names):
                destination = folder / f"{Path(name).stem}.npz"
                if destination.exists():
                    continue
                a, b, target = read_scene(archive, name)
                small_a, small_b = overview_inputs(a, b)
                with torch.inference_mode():
                    probability = probabilities(model, small_a[None], small_b[None], device)[0]
                    inputs = router_input(small_a.to(device), small_b.to(device), probability)
                    enlarged = F.interpolate(
                        probability[None, None],
                        size=(1024, 1024),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
                    coarse_prediction = (enlarged > 0.5).cpu().numpy()
                    fine_prediction = np.zeros((1024, 1024), dtype=np.uint8)
                    for first in range(0, 16, config["fine_batch_size"]):
                        tensors_a, tensors_b = [], []
                        tile_ids = range(first, min(first + config["fine_batch_size"], 16))
                        for tile in tile_ids:
                            row, col = divmod(tile, 4)
                            box = (col * 256, row * 256, (col + 1) * 256, (row + 1) * 256)
                            tensors_a.append(image_tensor(a.crop(box)))
                            tensors_b.append(image_tensor(b.crop(box)))
                        fine = probabilities(
                            model, torch.stack(tensors_a), torch.stack(tensors_b), device
                        )
                        for tile, p in zip(tile_ids, fine):
                            row, col = divmod(tile, 4)
                            fine_prediction[
                                row * 256 : (row + 1) * 256, col * 256 : (col + 1) * 256
                            ] = (p > 0.5).cpu().numpy()
                with destination.with_suffix(".tmp").open("wb") as stream:
                    np.savez_compressed(
                        stream,
                        inputs=inputs.cpu().numpy().astype(np.float16),
                        coarse=confusion_by_tile(coarse_prediction, target),
                        fine=confusion_by_tile(fine_prediction, target),
                    )
                destination.with_suffix(".tmp").replace(destination)
                if index % 20 == 0 or index == len(names) - 1:
                    print(f"{split}: {index+1}/{len(names)}", flush=True)
            (folder / "manifest.json").write_text(
                json.dumps({"split": split, "names": names, "count": len(names)}, indent=2)
            )
    print("Cache preparation complete", flush=True)


if __name__ == "__main__":
    main()
