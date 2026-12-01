"""Evaluate and time real sequential inference on every held-out scene."""

import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from .zoom import (
    ZoomRouter,
    read_scene,
    scene_names,
    full_predict,
    live_predict,
    confusion_by_tile,
    matrix_scores,
)
from .zoom_stop import load_stopping_models, live_stopping


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def main():
    config = json.loads(Path("configs/zoom_stopping.json").read_text())
    output = Path(config["output"])
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector, selector, policy = load_stopping_models(config, device)
    old = torch.load(config["initial_router"], map_location="cpu", weights_only=False)
    old_router = ZoomRouter().to(device).eval()
    old_router.load_state_dict(old["model"])
    names_of_methods = ["full_resolution", "previous_fixed8", "probability_stopping"]
    counts = {name: np.zeros(4, dtype=np.int64) for name in names_of_methods}
    timings = {name: [] for name in names_of_methods}
    scenes_result = []
    with zipfile.ZipFile("data/archives/test.zip") as archive:
        names = scene_names(archive)
        a, b, _ = read_scene(archive, names[0])
        full_predict(detector, a, b, device)
        live_predict(detector, old_router, a, b, 8, device)
        live_stopping(
            detector, selector, a, b, policy["threshold"], device, temperature=policy["temperature"]
        )
        for index, name in enumerate(names):
            a, b, target = read_scene(archive, name)
            method_order = names_of_methods[index % 3 :] + names_of_methods[: index % 3]
            for method in method_order:
                sync(device)
                begin = time.perf_counter()
                if method == "full_resolution":
                    prediction = full_predict(detector, a, b, device)
                elif method == "previous_fixed8":
                    prediction, _ = live_predict(detector, old_router, a, b, 8, device)
                else:
                    prediction, events, reason, _ = live_stopping(
                        detector,
                        selector,
                        a,
                        b,
                        policy["threshold"],
                        device,
                        temperature=policy["temperature"],
                    )
                sync(device)
                timings[method].append(time.perf_counter() - begin)
                matrix = confusion_by_tile(prediction, target).sum(0)
                counts[method] += matrix
                if method == "probability_stopping":
                    scenes_result.append(
                        {
                            "name": name,
                            "zooms": len(events),
                            "stop_reason": reason,
                            "events": events,
                            "counts": matrix.tolist(),
                        }
                    )
            if index % 20 == 0:
                print(f"Live evaluation: {index+1}/{len(names)}", flush=True)
    full_time = float(np.mean(timings["full_resolution"]))
    records = []
    for method in names_of_methods:
        times = timings[method]
        records.append(
            {
                "method": method,
                **matrix_scores(counts[method]),
                "mean_seconds": float(np.mean(times)),
                "median_seconds": float(np.median(times)),
                "std_seconds": float(np.std(times)),
                "speedup_vs_full": full_time / float(np.mean(times)),
                "timed_scenes": len(times),
            }
        )
    budgets = np.array([r["zooms"] for r in scenes_result])
    cached = json.loads((output / "test_results.json").read_text())
    original = json.loads(Path("artifacts/metrics/baseline_test.json").read_text())
    if abs(records[0]["f1"] - original["metrics"]["f1"]) > 1e-5:
        raise AssertionError("Full-resolution baseline was not reproduced")
    adaptive = next(r for r in records if r["method"] == "probability_stopping")
    replay_by_name = {r["name"]: r for r in cached["per_scene"]}
    same_order = sum(
        [event["tile"] for event in row["events"]]
        == replay_by_name[row["name"]]["order"][: row["zooms"]]
        and row["zooms"] == replay_by_name[row["name"]]["zooms"]
        for row in scenes_result
    )
    result = {
        "scenes": len(names),
        "threshold": policy["threshold"],
        "temperature": policy["temperature"],
        "records": records,
        "mean_zooms": float(budgets.mean()),
        "minimum_zooms": int(budgets.min()),
        "maximum_zooms": int(budgets.max()),
        "zoom_histogram": np.bincount(budgets, minlength=17).tolist(),
        "live_replay_same_path_scenes": same_order,
        "live_replay_f1_difference": adaptive["f1"] - cached["adaptive"]["f1"],
        "timing_scope": "all 128 original test scenes, once each per method after warm-up, rotated method order, synchronized CUDA; includes preprocessing, routing and CPU output assembly, excludes archive reads and evaluation scoring",
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "per_scene": scenes_result,
    }
    (output / "live_test_results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "per_scene"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
