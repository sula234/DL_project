"""Time the actual selected-tile path, not the all-region evaluation cache."""

import argparse
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from .model import build_model
from .zoom import (
    ZoomRouter,
    read_scene,
    scene_names,
    live_predict,
    full_predict,
    confusion_by_tile,
    selected_counts,
    matrix_scores,
    order_regions,
)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--scenes", type=int, default=8)
    args = parser.parse_args()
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
    with zipfile.ZipFile(f"data/archives/{args.split}.zip") as archive:
        names = scene_names(archive)[: args.scenes]
        scenes = [read_scene(archive, name) for name in names]
    # Check the live path against independently cached selection outcomes.
    a, b, target = scenes[0]
    predicted, order = live_predict(detector, router, a, b, 4, device)
    with np.load(Path(config["cache_root"]) / args.split / f"{Path(names[0]).stem}.npz") as cached:
        reference = matrix_scores(selected_counts(cached["coarse"], cached["fine"], order, 4))
        observed = matrix_scores(confusion_by_tile(predicted, target).sum(0))
        cache_order = order_regions(
            router(torch.from_numpy(cached["inputs"])[None].to(device=device, dtype=torch.float32))[
                0
            ]
            .detach()
            .cpu()
            .numpy()
        )
    if not np.array_equal(order, cache_order):
        raise AssertionError("Live router does not match cached-input ordering")
    if abs(reference["f1"] - observed["f1"]) > 0.0001:
        raise AssertionError("Live predictions disagree with cached evaluation")
    # Warm both paths before measuring; file/archive reads are outside timings.
    full_predict(detector, a, b, device)
    live_predict(detector, router, a, b, 4, device)
    records = []
    methods = [("full_resolution", 16)] + [
        (strategy, budget) for strategy in ("learned", "uncertainty") for budget in (1, 2, 4, 8)
    ]
    # Rotate method order across scenes to reduce systematic ordering effects.
    timings = {method: [] for method in methods}
    for scene_index, (a, b, _) in enumerate(scenes):
        shifted = methods[scene_index % len(methods) :] + methods[: scene_index % len(methods)]
        for strategy, budget in shifted:
            for _ in range(2):
                synchronize(device)
                begin = time.perf_counter()
                if strategy == "full_resolution":
                    full_predict(detector, a, b, device)
                else:
                    live_predict(detector, router, a, b, budget, device, strategy)
                synchronize(device)
                timings[(strategy, budget)].append(time.perf_counter() - begin)
    full_seconds = float(np.mean(timings[("full_resolution", 16)]))
    for (strategy, budget), values in timings.items():
        records.append(
            {
                "strategy": strategy,
                "budget": budget,
                "mean_seconds": float(np.mean(values)),
                "median_seconds": float(np.median(values)),
                "std_seconds": float(np.std(values)),
                "samples": len(values),
                "speedup_vs_full": full_seconds / float(np.mean(values)),
            }
        )
    result = {
        "split": args.split,
        "names": names,
        "repeats_per_scene": 2,
        "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "batch_size_fine_max": 8,
        "records": records,
        "live_cache_check": {"same_order": True, "f1_delta": observed["f1"] - reference["f1"]},
        "timing_scope": "preloaded PIL pair -> probability overview -> routing -> selected fine crops -> CPU binary mask; synchronized CUDA, excludes archive reads/model loading",
    }
    (output / f"{args.split}_runtime.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
