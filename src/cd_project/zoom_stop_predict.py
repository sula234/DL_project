"""Predict with a frozen calibrated probability threshold; no ground truth."""

import argparse
import json
from pathlib import Path
import time

from PIL import Image, ImageDraw
import torch

from .zoom_stop import load_stopping_models, live_stopping


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--maximum-zooms", type=int, choices=range(17), default=16)
    parser.add_argument("--output", type=Path, default=Path("runs/stopping_prediction"))
    args = parser.parse_args()
    config = json.loads(Path("configs/zoom_stopping.json").read_text())
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector, selector, policy = load_stopping_models(config, device)
    threshold = policy["threshold"] if args.threshold is None else args.threshold
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must lie in [0,1]")
    with Image.open(args.before) as image:
        a = image.convert("RGB")
    with Image.open(args.after) as image:
        b = image.convert("RGB")
    if a.size != (1024, 1024) or b.size != a.size:
        raise ValueError("Expected an aligned 1024x1024 image pair")
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    mask, events, reason, _ = live_stopping(
        detector,
        selector,
        a,
        b,
        threshold,
        device,
        maximum_zooms=args.maximum_zooms,
        temperature=policy["temperature"],
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    args.output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask * 255).save(args.output / "mask.png")
    preview = b.copy()
    draw = ImageDraw.Draw(preview)
    for event in events:
        row, col = divmod(event["tile"], 4)
        draw.rectangle(
            (col * 256, row * 256, (col + 1) * 256 - 1, (row + 1) * 256 - 1),
            outline="yellow",
            width=3,
        )
        draw.text(
            (col * 256 + 6, row * 256 + 6),
            f"{event['step']}: {event['predicted_usefulness_probability']:.2f}",
            fill="yellow",
        )
    preview.save(args.output / "selected_regions.jpg")
    result = {
        "threshold": threshold,
        "temperature": policy["temperature"],
        "maximum_zooms": args.maximum_zooms,
        "actual_zooms": len(events),
        "stop_reason": reason,
        "events": events,
        "seconds_first_run": elapsed,
        "ground_truth_required": False,
        "threshold_override": args.threshold is not None,
    }
    (args.output / "prediction.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
