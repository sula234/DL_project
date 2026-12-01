"""Store observed fine predictions for replay, never ground-truth feedback."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

from .model import build_model
from .zoom import read_scene, scene_names, image_tensor, probabilities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/zoom_stopping.json"))
    parser.add_argument(
        "--splits", nargs="+", choices=["train", "val", "test"], default=["train", "val"]
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(config["detector_checkpoint"], map_location="cpu", weights_only=False)
    detector = build_model(state["config"]).to(device).eval()
    detector.load_state_dict(state["model"])
    root = Path(config["feedback_root"])
    root.mkdir(parents=True, exist_ok=True)
    provenance = {
        "detector_sha256": hashlib.sha256(
            Path(config["detector_checkpoint"]).read_bytes()
        ).hexdigest(),
        "source": "predicted fine change probability, average pooled by 4; float16",
        "ground_truth_feedback": False,
    }
    provenance_path = root / "provenance.json"
    if provenance_path.exists() and json.loads(provenance_path.read_text()) != provenance:
        raise ValueError("Feedback cache provenance mismatch")
    provenance_path.write_text(json.dumps(provenance, indent=2))
    for split in args.splits:
        folder = root / split
        folder.mkdir(exist_ok=True)
        with zipfile.ZipFile(f"data/archives/{split}.zip") as archive:
            names = scene_names(archive)
            for index, name in enumerate(names):
                destination = folder / f"{Path(name).stem}.npy"
                if destination.exists():
                    continue
                a, b, _ = read_scene(archive, name)
                feedback = np.zeros((256, 256), dtype=np.float16)
                for start in (0, 8):
                    tensors_a, tensors_b = [], []
                    for tile in range(start, start + 8):
                        row, col = divmod(tile, 4)
                        box = (col * 256, row * 256, (col + 1) * 256, (row + 1) * 256)
                        tensors_a.append(image_tensor(a.crop(box)))
                        tensors_b.append(image_tensor(b.crop(box)))
                    fine = probabilities(
                        detector, torch.stack(tensors_a), torch.stack(tensors_b), device
                    )
                    down = F.avg_pool2d(fine[:, None], 4)[:, 0].cpu().numpy().astype(np.float16)
                    for tile, value in zip(range(start, start + 8), down):
                        row, col = divmod(tile, 4)
                        feedback[row * 64 : (row + 1) * 64, col * 64 : (col + 1) * 64] = value
                with destination.with_suffix(".tmp").open("wb") as stream:
                    np.save(stream, feedback)
                destination.with_suffix(".tmp").replace(destination)
                if index % 25 == 0 or index == len(names) - 1:
                    print(f"Feedback {split}: {index+1}/{len(names)}", flush=True)
            (folder / "manifest.json").write_text(json.dumps({"names": names, "count": len(names)}))
    print("Feedback cache complete", flush=True)


if __name__ == "__main__":
    main()
