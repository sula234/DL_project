"""Select a one-pass batch threshold on validation only, before test execution."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .zoom import utility, selected_counts, matrix_scores, order_regions
from .zoom_train import load_cache
from .zoom_stop import StoppingRouter, state_input
from .zoom_stop_evaluate import fit_temperature
from .zoom_batch import select_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/zoom_stopping.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/zoom_batch_stopping"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    source = Path(config["output"])
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if (output / "policy.json").exists():
        raise FileExistsError("Batched policy already frozen")
    checkpoint = torch.load(source / "best_router.pt", map_location="cpu", weights_only=False)
    old_policy = json.loads((source / "policy.json").read_text())
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StoppingRouter().to(device).eval()
    model.load_state_dict(checkpoint["model"])
    data = load_cache(config["cache_root"], "val", 64)
    predictions = []
    with torch.inference_mode():
        for start in range(0, 64, 16):
            base = data["inputs"][start : start + 16].to(device=device, dtype=torch.float32)
            visited = torch.zeros(len(base), 16, dtype=torch.bool, device=device)
            logits, _ = model(state_input(base, base[:, 6], visited))
            predictions.append(logits.cpu())
        logits = torch.cat(predictions)
    gains = utility(data["coarse"], data["fine"], checkpoint["experiment"]["reference_f1"])
    labels = torch.from_numpy((gains > config["minimum_useful_gain"]).astype(np.float32))
    temperature = fit_temperature(logits.flatten(), labels.flatten())
    chances = (logits / temperature).sigmoid().numpy()
    full = matrix_scores(data["fine"].sum(axis=(0, 1)))
    target = full["f1"] - config["validation_f1_tolerance"]
    records = []
    for threshold in config["threshold_grid"]:
        choices = [select_batch(p, threshold) for p in chances]
        counts = sum(
            (
                selected_counts(c, f, order_regions(p), len(choice))
                for c, f, p, choice in zip(data["coarse"], data["fine"], chances, choices)
            ),
            np.zeros(4, dtype=np.int64),
        )
        budgets = np.array([len(choice) for choice in choices])
        records.append(
            {
                "threshold": threshold,
                "mean_zooms": float(budgets.mean()),
                "zoom_histogram": np.bincount(budgets, minlength=17).tolist(),
                **matrix_scores(counts),
            }
        )
    selected = min(
        [r for r in records if r["f1"] >= target], key=lambda r: (r["mean_zooms"], -r["f1"])
    )
    policy = {
        "mode": "one selector pass followed by one fine batch of size 0..16",
        "threshold": selected["threshold"],
        "temperature": temperature,
        "maximum_zooms": 16,
        "fine_batch_size": 16,
        "router_sha256": old_policy["router_sha256"],
        "router_epoch": old_policy["router_epoch"],
        "router_source": str(source / "best_router.pt"),
        "validation_target_f1": target,
        "validation_selected": selected,
        "validation_full_resolution": full,
        "threshold_selected_on": "validation only; minimize mean zooms within 0.5 F1 percentage points",
        "test_used_before_freeze": False,
        "retrained": False,
        "notes": "Reuse trained selector at its initial unvisited state; recalibrate probability and threshold for one-pass inference.",
    }
    (output / "policy.json").write_text(json.dumps(policy, indent=2))
    (output / "validation_thresholds.json").write_text(json.dumps(records, indent=2))
    print(json.dumps(policy, indent=2))


if __name__ == "__main__":
    main()
