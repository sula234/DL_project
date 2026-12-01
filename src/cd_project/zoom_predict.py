"""Run adaptive zoom on a user-provided 1024x1024 image pair, without labels."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from .model import build_model
from .zoom import ZoomRouter, live_predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--budget", type=int, choices=range(17), default=4)
    parser.add_argument(
        "--strategy", choices=["learned", "uncertainty", "change_probability"], default="learned"
    )
    parser.add_argument("--output", type=Path, default=Path("runs/zoom_prediction"))
    args = parser.parse_args()
    config = json.loads(Path("configs/adaptive_zoom.json").read_text())
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with Image.open(args.before) as image:
        a = image.convert("RGB")
    with Image.open(args.after) as image:
        b = image.convert("RGB")
    if a.size != (1024, 1024) or b.size != a.size:
        raise ValueError("This first prototype requires an aligned 1024x1024 pair")
    state = torch.load(config["checkpoint"], map_location="cpu", weights_only=False)
    detector = build_model(state["config"]).to(device).eval()
    detector.load_state_dict(state["model"])
    router_state = torch.load(
        Path(config["output"]) / "best_router.pt", map_location="cpu", weights_only=False
    )
    router = ZoomRouter().to(device).eval()
    router.load_state_dict(router_state["model"])
    if device.type == "cuda":
        torch.cuda.synchronize()
    begin = time.perf_counter()
    mask, order = live_predict(detector, router, a, b, args.budget, device, args.strategy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    args.output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask * 255).save(args.output / "mask.png")
    overlay = Image.blend(
        b,
        Image.fromarray(np.stack([mask * 255, np.zeros_like(mask), np.zeros_like(mask)], axis=-1)),
        0.35,
    )
    draw = ImageDraw.Draw(overlay)
    for rank, tile in enumerate(order[: args.budget]):
        row, col = divmod(int(tile), 4)
        draw.rectangle(
            (col * 256, row * 256, (col + 1) * 256 - 1, (row + 1) * 256 - 1),
            outline="yellow",
            width=3,
        )
        draw.text((col * 256 + 8, row * 256 + 8), str(rank + 1), fill="yellow")
    overlay.save(args.output / "selected_regions.jpg")
    result = {
        "before": str(args.before),
        "after": str(args.after),
        "strategy": args.strategy,
        "budget": args.budget,
        "region_order": order.tolist(),
        "selected_regions": order[: args.budget].tolist(),
        "region_indexing": "row-major 4x4 grid, 0-based",
        "seconds_first_run": elapsed,
        "ground_truth_required": False,
        "detector_input_units": 1 + args.budget,
    }
    (args.output / "prediction.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
