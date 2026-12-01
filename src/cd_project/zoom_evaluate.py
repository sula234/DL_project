"""Evaluate fixed zoom rankings at matched budgets; ground truth only scores them."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .zoom import ZoomRouter, heuristic_scores, utility, FIXED_ORDER, selected_counts, matrix_scores
from .zoom_train import load_cache, predict_scores, evaluate_orders


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    config = json.loads(Path("configs/adaptive_zoom.json").read_text())
    output = Path(config["output"])
    frozen = json.loads((output / "frozen_router.json").read_text())
    if hashlib.sha256((output / "best_router.pt").read_bytes()).hexdigest() != frozen["sha256"]:
        raise ValueError("Router changed after being frozen")
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(output / "best_router.pt", map_location="cpu", weights_only=False)
    data = load_cache(config["cache_root"], args.split, {"val": 64, "test": 128}[args.split])
    provenance = json.loads((Path(config["cache_root"]) / "provenance.json").read_text())
    if provenance != state["experiment"]["provenance"]:
        raise ValueError("Detector cache differs from router training")
    model = ZoomRouter().to(device).eval()
    model.load_state_dict(state["model"])
    rankings = {
        "learned": predict_scores(model, data["inputs"], device),
        "uncertainty": np.stack([heuristic_scores(x.numpy(), 7) for x in data["inputs"]]),
        "change_probability": np.stack([heuristic_scores(x.numpy(), 6) for x in data["inputs"]]),
        "fixed_spread": np.tile(np.argsort(FIXED_ORDER) * -1.0, (len(data["names"]), 1)),
        "oracle_utility": utility(
            data["coarse"], data["fine"], state["experiment"]["reference_f1"]
        ),
    }
    records = []
    for strategy, ranking in rankings.items():
        metrics = evaluate_orders(data, ranking, config["budgets"])
        for budget, scores in metrics.items():
            records.append(
                {
                    "strategy": strategy,
                    "budget": budget,
                    "f1_std": 0.0,
                    "model_input_units": 1 + budget,
                    "deployable": strategy != "oracle_utility",
                    **scores,
                }
            )
    for budget in config["budgets"]:
        trials = []
        for repeat in range(config["random_repeats"]):
            rng = np.random.default_rng(config["seed"] + repeat)
            counts = sum(
                (
                    selected_counts(c, f, rng.permutation(16), budget)
                    for c, f in zip(data["coarse"], data["fine"])
                ),
                np.zeros(4, dtype=np.int64),
            )
            trials.append(matrix_scores(counts))
        record = {
            "strategy": "random",
            "budget": budget,
            "f1_std": float(np.std([t["f1"] for t in trials])),
            "model_input_units": 1 + budget,
            "deployable": True,
        }
        record.update({key: float(np.mean([t[key] for t in trials])) for key in trials[0]})
        records.append(record)
    for record in records:
        if (
            abs(sum(record[key] for key in ("tn", "fp", "fn", "tp")) - len(data["names"]) * 1024**2)
            > 0.1
        ):
            raise AssertionError("Evaluation did not cover the full scene pixels")
    full = matrix_scores(data["fine"].sum(axis=(0, 1)))
    coarse = matrix_scores(data["coarse"].sum(axis=(0, 1)))
    destination = output / f"{args.split}_results.json"
    result = {
        "split": args.split,
        "scenes": len(data["names"]),
        "router_epoch": state["epoch"],
        "router_sha256": frozen["sha256"],
        "full_resolution": full,
        "overview_only": coarse,
        "records": records,
        "random_repeats": config["random_repeats"],
        "oracle_note": "Uses ground truth; hindsight diagnostic, not an achievable upper bound or deployable strategy",
        "cost_note": "Input units count 256x256 pairs; online runtime must include routing and preprocessing",
        "config": config,
    }
    destination.write_text(json.dumps(result, indent=2))
    with (output / f"{args.split}_budget_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Full-resolution F1: {full['f1']:.6f}; overview F1: {coarse['f1']:.6f}")
    for budget in config["budgets"]:
        print(budget, {r["strategy"]: round(r["f1"], 5) for r in records if r["budget"] == budget})
    print(destination)


if __name__ == "__main__":
    main()
