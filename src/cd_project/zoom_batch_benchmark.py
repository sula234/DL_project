"""Evaluate one-pass batched selection against equally batched full inference."""

import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from .zoom import full_predict, read_scene, scene_names, confusion_by_tile, matrix_scores
from .zoom_stop import live_stopping
from .zoom_batch import load_batch_models, live_batched


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def main():
    output = Path("runs/zoom_batch_stopping")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector, selector, policy = load_batch_models(device)
    source_config = json.loads(Path("configs/zoom_stopping.json").read_text())
    sequential_policy = json.loads((Path(source_config["output"]) / "policy.json").read_text())
    methods = ["full_batch16", "previous_sequential", "selected_batch"]
    counts = {method: np.zeros(4, dtype=np.int64) for method in methods}
    timings = {method: [] for method in methods}
    scenes = []
    with zipfile.ZipFile("data/archives/test.zip") as archive:
        names = scene_names(archive)
        a, b, _ = read_scene(archive, names[0])
        full_predict(detector, a, b, device, batch_size=16)
        live_stopping(
            detector,
            selector,
            a,
            b,
            sequential_policy["threshold"],
            device,
            temperature=sequential_policy["temperature"],
        )
        live_batched(
            detector, selector, a, b, policy["threshold"], device, temperature=policy["temperature"]
        )
        for index, name in enumerate(names):
            a, b, target = read_scene(archive, name)
            order = methods[index % 3 :] + methods[: index % 3]
            for method in order:
                sync(device)
                start = time.perf_counter()
                if method == "full_batch16":
                    mask = full_predict(detector, a, b, device, batch_size=16)
                elif method == "previous_sequential":
                    mask, _, _, _ = live_stopping(
                        detector,
                        selector,
                        a,
                        b,
                        sequential_policy["threshold"],
                        device,
                        temperature=sequential_policy["temperature"],
                    )
                else:
                    mask, selected, chances = live_batched(
                        detector,
                        selector,
                        a,
                        b,
                        policy["threshold"],
                        device,
                        temperature=policy["temperature"],
                    )
                sync(device)
                elapsed = time.perf_counter() - start
                timings[method].append(elapsed)
                counts[method] += confusion_by_tile(mask, target).sum(0)
                if method == "selected_batch":
                    scenes.append(
                        {
                            "name": name,
                            "zooms": len(selected),
                            "selected": selected.tolist(),
                            "probabilities": chances.tolist(),
                            "seconds": elapsed,
                            "selector_calls": 1,
                            "fine_detector_calls": int(len(selected) > 0),
                        }
                    )
            if index % 20 == 0:
                print(f"Batched test: {index+1}/{len(names)}", flush=True)
    full_time = float(np.mean(timings["full_batch16"]))
    sequential_time = float(np.mean(timings["previous_sequential"]))
    records = [
        {
            "method": method,
            **matrix_scores(counts[method]),
            "mean_seconds": float(np.mean(timings[method])),
            "median_seconds": float(np.median(timings[method])),
            "std_seconds": float(np.std(timings[method])),
            "speedup_vs_full_batch16": full_time / float(np.mean(timings[method])),
            "speedup_vs_sequential": sequential_time / float(np.mean(timings[method])),
        }
        for method in methods
    ]
    original = json.loads(Path("artifacts/metrics/baseline_test.json").read_text())
    if abs(records[0]["f1"] - original["metrics"]["f1"]) > 0.0001:
        raise AssertionError("Full-batch reference differs materially from baseline")
    budgets = np.array([scene["zooms"] for scene in scenes])
    result = {
        "scenes": len(names),
        "policy": policy,
        "records": records,
        "mean_zooms": float(budgets.mean()),
        "minimum_zooms": int(budgets.min()),
        "maximum_zooms": int(budgets.max()),
        "zoom_histogram": np.bincount(budgets, minlength=17).tolist(),
        "per_scene": scenes,
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "peak_allocated_gpu_mib": torch.cuda.max_memory_allocated() / 1024**2
        if device.type == "cuda"
        else None,
        "timing_scope": "all 128 test scenes, one warm execution each per method, rotated method order, synchronized CUDA; excludes ZIP reads/scoring; full reference and selected method both support one fine batch up to 16",
    }
    (output / "test_results.json").write_text(json.dumps(result, indent=2))
    print(
        json.dumps({k: v for k, v in result.items() if k not in ("per_scene", "policy")}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
