"""Evaluate a frozen checkpoint on one complete split, without training."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import torch
from torch.utils.data import DataLoader

from .data import ChangeDataset
from .model import build_model
from .train import run_epoch, seed_worker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    if config.get("overfit_samples") or config.get("debug_limit_batches"):
        raise ValueError("Final evaluation requires a full baseline checkpoint")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if config.get("dataset_mode") == "full_image":
        from .full_data import FullSceneDataset

        dataset = FullSceneDataset(config["data_root"], args.split, augment=False)
    else:
        dataset = ChangeDataset(config["data_root"], args.split, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
    )
    model = build_model(config).to(device)
    model.load_state_dict(state["model"])
    amp = config["amp"] and device.type == "cuda"
    begin = time.perf_counter()
    metrics = run_epoch(model, loader, device, amp=amp)
    elapsed = time.perf_counter() - begin
    image_size = config.get("input_size", 256)
    expected_pixels = len(dataset) * image_size * image_size
    observed_pixels = sum(metrics[key] for key in ("tp", "fp", "fn", "tn"))
    if observed_pixels != expected_pixels:
        raise AssertionError((observed_pixels, expected_pixels))
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    result = {
        "timestamp": datetime.now(ZoneInfo("Asia/Qyzylorda")).isoformat(timespec="seconds"),
        "split": args.split,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": digest,
        "checkpoint_epoch": state["epoch"] + 1,
        "seed": config["seed"],
        "samples": len(dataset),
        "pixels": observed_pixels,
        "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "torch": torch.__version__,
        "amp": amp,
        "metrics": metrics,
        "evaluation_seconds": elapsed,
        "selection": "highest changed-class validation F1; no test tuning",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
