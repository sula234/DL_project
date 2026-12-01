"""Coverage recall of connected changed regions; not building-instance mAP."""

import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
import torch

from .model import build_model
from .zoom import (
    ZoomRouter,
    live_predict,
    full_predict,
    to_tiles,
    from_tiles,
    read_scene,
    scene_names,
    order_regions,
    heuristic_scores,
)


def main():
    config = json.loads(Path("configs/adaptive_zoom.json").read_text())
    output = Path(config["output"])
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(config["checkpoint"], map_location="cpu", weights_only=False)
    detector = build_model(state["config"]).to(device).eval()
    detector.load_state_dict(state["model"])
    router_state = torch.load(output / "best_router.pt", map_location="cpu", weights_only=False)
    router = ZoomRouter().to(device).eval()
    router.load_state_dict(router_state["model"])
    records = {
        (strategy, budget): {
            size: {"recovered": 0, "total": 0} for size in ("small", "medium", "large")
        }
        for strategy in ("learned", "uncertainty")
        for budget in (0, 2, 4, 8, 16)
    }
    with zipfile.ZipFile("data/archives/test.zip") as archive:
        names = scene_names(archive)
        for index, name in enumerate(names):
            a, b, target = read_scene(archive, name)
            coarse, learned = live_predict(detector, router, a, b, 0, device)
            fine = full_predict(detector, a, b, device)
            with np.load(Path(config["cache_root"]) / "test" / f"{Path(name).stem}.npz") as cached:
                uncertainty = order_regions(heuristic_scores(cached["inputs"], 7))
            _, labels, stats, _ = cv2.connectedComponentsWithStats(target, connectivity=8)
            areas = stats[1:, cv2.CC_STAT_AREA]
            groups = {
                "small": areas <= 256,
                "medium": (areas > 256) & (areas <= 1024),
                "large": areas > 1024,
            }
            coarse_tiles, fine_tiles = to_tiles(coarse), to_tiles(fine)
            for (strategy, budget), record in records.items():
                order = learned if strategy == "learned" else uncertainty
                tiles = coarse_tiles.copy()
                tiles[order[:budget]] = fine_tiles[order[:budget]]
                prediction = from_tiles(tiles)
                coverage = np.bincount(
                    labels.ravel(), weights=prediction.ravel(), minlength=len(stats)
                )[1:]
                recovered = coverage >= 0.5 * areas
                for size, group in groups.items():
                    record[size]["total"] += int(group.sum())
                    record[size]["recovered"] += int((recovered & group).sum())
            if index % 20 == 0:
                print(f"Size analysis: {index+1}/{len(names)}", flush=True)
    result = []
    for (strategy, budget), groups in records.items():
        for size, counts in groups.items():
            result.append(
                {
                    "strategy": strategy,
                    "budget": budget,
                    "size": size,
                    **counts,
                    "coverage_recall": counts["recovered"] / counts["total"]
                    if counts["total"]
                    else 0,
                }
            )
    (output / "test_size_metrics.json").write_text(
        json.dumps(
            {
                "records": result,
                "definition": "8-connected changed regions; small<=256 px, medium<=1024 px, large>1024 px; recovered if >=50% of true-region pixels predicted positive. Not building-instance mAP.",
            },
            indent=2,
        )
    )
    print("Size analysis complete", flush=True)


if __name__ == "__main__":
    main()
