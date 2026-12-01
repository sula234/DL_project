"""Calibrate a stopping threshold on validation, then evaluate the frozen policy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .zoom import utility, selected_counts, matrix_scores
from .zoom_train import load_cache
from .zoom_stop import StoppingRouter, state_input
from .zoom_stop_train import load_feedback, validation_logits


@torch.inference_mode()
def rollout(model, data, feedback, device, temperature):
    model.eval()
    base = data["inputs"].to(device=device, dtype=torch.float32)
    feedback = feedback.to(device=device, dtype=torch.float32)
    n = len(base)
    visited = torch.zeros(n, 16, dtype=torch.bool, device=device)
    orders = np.empty((n, 16), dtype=np.int64)
    chances = np.empty((n, 16), dtype=np.float32)
    for step in range(16):
        logits, _ = model(state_input(base, feedback, visited))
        probabilities = (logits / temperature).sigmoid().masked_fill(visited, -1)
        confidence, choice = probabilities.max(1)
        orders[:, step] = choice.cpu().numpy()
        chances[:, step] = confidence.cpu().numpy()
        visited[torch.arange(n, device=device), choice] = True
    return orders, chances


def evaluate_threshold(data, orders, chances, threshold):
    below = chances < threshold
    budgets = np.where(below.any(1), below.argmax(1), 16)
    counts = sum(
        (
            selected_counts(c, f, order, int(k))
            for c, f, order, k in zip(data["coarse"], data["fine"], orders, budgets)
        ),
        np.zeros(4, dtype=np.int64),
    )
    return {
        "threshold": float(threshold),
        "mean_zooms": float(budgets.mean()),
        "minimum_zooms": int(budgets.min()),
        "maximum_zooms": int(budgets.max()),
        "zoom_histogram": np.bincount(budgets, minlength=17).tolist(),
        **matrix_scores(counts),
    }, budgets


def fit_temperature(logits, target):
    logits = logits.detach().clone()
    log_temperature = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=60)

    def closure():
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 20)
        loss = F.binary_cross_entropy_with_logits(logits / temperature, target)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().exp().clamp(0.05, 20))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/zoom_stopping.json"))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = Path(config["output"])
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = output / "best_router.pt"
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = StoppingRouter().to(device).eval()
    model.load_state_dict(checkpoint["model"])
    data = load_cache(config["cache_root"], args.split, {"val": 64, "test": 128}[args.split])
    feedback = load_feedback(config, args.split, data["names"])
    reference = checkpoint["experiment"]["reference_f1"]
    if args.split == "val":
        if (output / "policy.json").exists():
            raise FileExistsError("Policy already frozen; preserve it instead of recalibrating")
        logits, scenes, tiles = validation_logits(model, data, feedback, config, device)
        gains = utility(data["coarse"], data["fine"], reference)
        targets = torch.from_numpy((gains > config["minimum_useful_gain"]).astype(np.float32))[
            scenes, tiles
        ]
        temperature = fit_temperature(logits, targets)
        orders, chances = rollout(model, data, feedback, device, temperature)
        records = [
            evaluate_threshold(data, orders, chances, threshold)[0]
            for threshold in config["threshold_grid"]
        ]
        full = matrix_scores(data["fine"].sum(axis=(0, 1)))
        target_f1 = full["f1"] - config["validation_f1_tolerance"]
        feasible = [r for r in records if r["f1"] >= target_f1]
        selected = min(feasible, key=lambda r: (r["mean_zooms"], -r["f1"]))
        policy = {
            "threshold": selected["threshold"],
            "temperature": temperature,
            "maximum_zooms": 16,
            "router_sha256": digest,
            "router_epoch": checkpoint["epoch"],
            "validation_target_f1": target_f1,
            "validation_selected": selected,
            "calibration_bce_before": F.binary_cross_entropy_with_logits(logits, targets).item(),
            "calibration_bce_after": F.binary_cross_entropy_with_logits(
                logits / temperature, targets
            ).item(),
            "threshold_selected_on": "validation only; favor accuracy within 0.5 F1 percentage points",
            "test_used_before_freeze": False,
            "config": config,
        }
        (output / "policy.json").write_text(json.dumps(policy, indent=2))
        (output / "validation_thresholds.json").write_text(json.dumps(records, indent=2))
    else:
        policy = json.loads((output / "policy.json").read_text())
        if policy["router_sha256"] != digest:
            raise ValueError("Router differs from frozen policy")
        orders, chances = rollout(model, data, feedback, device, policy["temperature"])
    metrics, budgets = evaluate_threshold(data, orders, chances, policy["threshold"])
    result = {
        "split": args.split,
        "scenes": len(data["names"]),
        "policy": policy,
        "adaptive": metrics,
        "full_resolution": matrix_scores(data["fine"].sum(axis=(0, 1))),
        "per_scene": [
            {
                "name": name,
                "zooms": int(k),
                "order": order.tolist(),
                "next_probabilities": probability.tolist(),
            }
            for name, k, order, probability in zip(data["names"], budgets, orders, chances)
        ],
    }
    (output / f"{args.split}_results.json").write_text(json.dumps(result, indent=2))
    print(
        json.dumps({key: value for key, value in result.items() if key != "per_scene"}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
