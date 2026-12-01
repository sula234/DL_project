"""Run probability-threshold selection once and process selected regions together."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw
import torch

from .zoom_batch import load_batch_models, live_batched


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--maximum-zooms", type=int, choices=range(17), default=16)
    parser.add_argument("--output", type=Path, default=Path("runs/batch_prediction"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector, selector, policy = load_batch_models(device)
    with Image.open(args.before) as im:
        before = im.convert("RGB")
    with Image.open(args.after) as im:
        after = im.convert("RGB")
    if before.size != (1024, 1024) or after.size != before.size:
        raise ValueError("Expected an aligned 1024x1024 pair")
    threshold = policy["threshold"] if args.threshold is None else args.threshold
    mask, selected, chances = live_batched(
        detector,
        selector,
        before,
        after,
        threshold,
        device,
        temperature=policy["temperature"],
        maximum_zooms=args.maximum_zooms,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask * 255).save(args.output / "mask.png")
    preview = after.copy()
    draw = ImageDraw.Draw(preview)
    for tile in selected:
        row, col = divmod(int(tile), 4)
        draw.rectangle(
            (col * 256, row * 256, (col + 1) * 256 - 1, (row + 1) * 256 - 1),
            outline="yellow",
            width=3,
        )
        draw.text((col * 256 + 6, row * 256 + 6), f"P={chances[tile]:.2f}", fill="yellow")
    preview.save(args.output / "selected_regions.jpg")
    result = {
        "mode": "batched",
        "threshold": threshold,
        "actual_zooms": len(selected),
        "selected": selected.tolist(),
        "probabilities": chances.tolist(),
        "selector_calls": 1,
        "fine_detector_calls": int(len(selected) > 0),
        "maximum_zooms": args.maximum_zooms,
        "ground_truth_required": False,
    }
    (args.output / "prediction.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
