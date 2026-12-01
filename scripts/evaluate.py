"""Evaluate the frozen LEVIR-CD detector and batched selector without changing policies."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from cd_project.zoom import confusion_by_tile, full_predict, matrix_scores, read_scene, scene_names
from cd_project.zoom_batch import live_batched, load_batch_models


def synchronize(device: torch.device) -> None:
    """Wait for CUDA work before reading the wall clock."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> None:
    """Write pooled accuracy, per-scene timings, a metrics table and execution log."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/zoom_stopping.json"))
    parser.add_argument("--policy", type=Path, default=Path("runs/zoom_batch_stopping/policy.json"))
    parser.add_argument("--archive", type=Path, default=Path("data/archives/test.zip"))
    parser.add_argument("--output", type=Path, default=Path("results/local/evaluation"))
    parser.add_argument("--limit", type=int, default=0, help="Debug only: use fewer test scenes")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    if args.output.exists():
        raise FileExistsError(f"Choose a new --output directory: {args.output}")
    config = json.loads(args.config.read_text())
    seed = config["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    detector, selector, policy = load_batch_models(device, args.config, args.policy)
    methods = ["full_batch16", "selected_batch"]
    counts = {name: np.zeros(4, dtype=np.int64) for name in methods}
    timings = {name: [] for name in methods}
    per_scene = []

    def predict(method, a, b):
        if method == "full_batch16":
            return full_predict(detector, a, b, device, batch_size=16), 16
        mask, selected, _ = live_batched(
            detector, selector, a, b, policy["threshold"], device, temperature=policy["temperature"]
        )
        return mask, len(selected)

    with zipfile.ZipFile(args.archive) as archive:
        names = scene_names(archive)
        if args.limit:
            names = names[: args.limit]
        if not names:
            raise ValueError("No scenes found in test archive")
        a, b, _ = read_scene(archive, names[0])
        for method in methods:
            for _ in range(3):
                predict(method, a, b)
        args.output.mkdir(parents=True)
        with (args.output / "evaluation.log").open("w", encoding="utf-8") as log:
            for index, name in enumerate(names):
                a, b, target = read_scene(archive, name)
                record = {"name": name}
                for method in methods[index % 2 :] + methods[: index % 2]:
                    synchronize(device)
                    start = time.perf_counter()
                    mask, selected = predict(method, a, b)
                    synchronize(device)
                    elapsed = time.perf_counter() - start
                    counts[method] += confusion_by_tile(mask, target).sum(0)
                    timings[method].append(elapsed)
                    record[method] = {"seconds": elapsed, "regions": selected}
                per_scene.append(record)
                message = f"{index + 1}/{len(names)} {name}"
                print(message, flush=True)
                log.write(message + "\n")
                log.flush()
    records = [
        {
            "method": name,
            **matrix_scores(counts[name]),
            "mean_ms": float(np.mean(timings[name])) * 1000,
            "median_ms": float(np.median(timings[name])) * 1000,
            "p90_ms": float(np.percentile(timings[name], 90)) * 1000,
        }
        for name in methods
    ]
    result = {
        "dataset": "LEVIR-CD",
        "split": "test",
        "seed": seed,
        "scenes": len(names),
        "debug": bool(args.limit),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "policy": policy,
        "detector_sha256": hashlib.sha256(
            Path(config["detector_checkpoint"]).read_bytes()
        ).hexdigest(),
        "selector_sha256": policy["router_sha256"],
        "records": records,
        "per_scene": per_scene,
        "timing_scope": "Three warmups per method; rotated order; synchronized CUDA; "
        "includes preprocessing, transfers, inference and mask assembly; excludes ZIP I/O and scoring.",
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
