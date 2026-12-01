"""Export frozen measurements, plots, logs and checkpoint checksums."""

import csv
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Build submission outputs from the saved LEVIR-CD experiment records."""
    output = ROOT / "results"
    for folder in ("metrics", "plots", "logs"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    sources = {
        "artifacts/metrics/baseline_test.json": "metrics/baseline_test.json",
        "runs/zoom_batch_stopping/test_results.json": "metrics/batched_test.json",
        "runs/zoom_batch_stopping/validation_thresholds.json": "metrics/validation_thresholds.json",
        "runs/whole_image_timing/results.json": "metrics/whole_image_timing.json",
        "runs/baseline_seed42/metrics.csv": "logs/detector_training.csv",
        "runs/baseline_seed42/stdout.log": "logs/detector_training.txt",
        "runs/baseline_seed42/environment.json": "logs/detector_environment.json",
        "runs/adaptive_zoom/router_history.csv": "logs/initial_selector_training.csv",
        "runs/zoom_stopping/training.csv": "logs/selector_training.csv",
        "reports/main/assets/quality_and_speed.png": "plots/quality_and_speed.png",
        "reports/main/assets/zoom_distribution.png": "plots/zoom_distribution.png",
        "reports/main/assets/test_examples.jpg": "plots/test_examples.jpg",
        "overleaf_ieee_template/figures/results_tile_selection.pdf": "plots/levir_tile_selection.pdf",
        "overleaf_ieee_template/figures/whu_a_validation_tradeoff.png": "plots/whu_validation_tradeoff.png",
        "overleaf_ieee_template/figures/whu_b_test_tile_counts.png": "plots/whu_test_tile_counts.png",
    }
    for source, destination in sources.items():
        if (ROOT / source).is_file():
            shutil.copyfile(ROOT / source, output / destination)
        elif not (output / destination).is_file():
            raise FileNotFoundError(f"Missing both original and frozen export: {source}")
    quality = json.loads((ROOT / "runs/zoom_batch_stopping/test_results.json").read_text())
    timing = json.loads((ROOT / "runs/whole_image_timing/results.json").read_text())
    timed = {record["method"]: record for record in timing["records"]}
    rows = []
    for name, timing_name in (
        ("full_batch16", "all_16_crops_batch16"),
        ("selected_batch", "selected_batch_zoom"),
    ):
        record = next(record for record in quality["records"] if record["method"] == name)
        rows.append(
            {
                "dataset": "LEVIR-CD",
                "method": name,
                "test_scenes": quality["scenes"],
                "precision_percent": record["precision"] * 100,
                "recall_percent": record["recall"] * 100,
                "f1_percent": record["f1"] * 100,
                "iou_percent": record["iou"] * 100,
                **{key: timed[timing_name][key] for key in ("mean_ms", "median_ms", "p90_ms")},
            }
        )
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    checkpoints = []
    for name in (
        "artifacts/models/bit_best.pt",
        "artifacts/models/zoom_selector.pt",
        "runs/adaptive_zoom/best_router.pt",
        "runs/zoom_stopping/best_router.pt",
    ):
        path = ROOT / name
        checkpoints.append(
            {
                "path": name,
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    manifest = {
        "dataset": "LEVIR-CD",
        "seed": 42,
        "checkpoints": checkpoints,
        "sources": sources,
        "metrics_table_sources": {
            "quality": "runs/zoom_batch_stopping/test_results.json",
            "latency": "runs/whole_image_timing/results.json",
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Exported {len(sources)} outputs and {len(checkpoints)} checkpoint hashes")


if __name__ == "__main__":
    main()
