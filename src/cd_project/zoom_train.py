"""Train a small utility regressor using original training scenes only."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from .zoom import ZoomRouter, matrix_scores, selected_counts, order_regions, utility


def load_cache(root, split, expected=None):
    folder = Path(root) / split
    manifest = json.loads((folder / "manifest.json").read_text())
    names = manifest["names"]
    if expected is not None and len(names) != expected:
        raise ValueError(f"Expected {expected} {split} scenes, found {len(names)}")
    inputs = torch.empty((len(names), 8, 256, 256), dtype=torch.float16)
    coarse, fine = [], []
    for index, name in enumerate(names):
        with np.load(folder / f"{Path(name).stem}.npz") as data:
            inputs[index].copy_(torch.from_numpy(data["inputs"]))
            coarse.append(data["coarse"])
            fine.append(data["fine"])
    return {"names": names, "inputs": inputs, "coarse": np.stack(coarse), "fine": np.stack(fine)}


@torch.inference_mode()
def predict_scores(model, inputs, device, batch_size=16):
    model.eval()
    return np.concatenate(
        [
            model(inputs[start : start + batch_size].to(device=device, dtype=torch.float32))
            .cpu()
            .numpy()
            for start in range(0, len(inputs), batch_size)
        ]
    )


def evaluate_orders(data, rankings, budgets):
    result = {}
    orders = [order_regions(score) for score in rankings]
    for budget in budgets:
        counts = sum(
            (
                selected_counts(c, f, order, budget)
                for c, f, order in zip(data["coarse"], data["fine"], orders)
            ),
            np.zeros(4, dtype=np.int64),
        )
        result[budget] = matrix_scores(counts)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/adaptive_zoom.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    torch.set_num_threads(4)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "best_router.pt").exists():
        raise FileExistsError("Existing router experiment: preserve it or change config output")
    train = load_cache(config["cache_root"], "train", 445)
    val = load_cache(config["cache_root"], "val", 64)
    if set(train["names"]) & set(val["names"]):
        raise ValueError("Scene overlap")
    provenance = json.loads((Path(config["cache_root"]) / "provenance.json").read_text())
    reference_f1 = matrix_scores(train["coarse"].sum(axis=(0, 1)))["f1"]
    target = utility(train["coarse"], train["fine"], reference_f1).astype(np.float32)
    target_mean, target_std = float(target.mean()), max(float(target.std()), 1e-6)
    target = torch.from_numpy((target - target_mean) / target_std)
    model = ZoomRouter().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["router_learning_rate"],
        weight_decay=config["router_weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["router_epochs"])
    generator = torch.Generator().manual_seed(seed)
    best = -1.0
    metadata = {
        "config": config,
        "provenance": provenance,
        "reference_f1": reference_f1,
        "target_mean": target_mean,
        "target_std": target_std,
        "router_parameters": sum(p.numel() for p in model.parameters()),
        "train_scenes": 445,
        "validation_scenes": 64,
        "coarse_train": matrix_scores(train["coarse"].sum(axis=(0, 1))),
        "coarse_val": matrix_scores(val["coarse"].sum(axis=(0, 1))),
        "fine_val": matrix_scores(val["fine"].sum(axis=(0, 1))),
        "test_used_for_training_or_selection": False,
    }
    (output / "experiment.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)
    for epoch in range(config["router_epochs"]):
        begin = time.perf_counter()
        model.train()
        permutation = torch.randperm(len(target), generator=generator)
        total = 0.0
        for start in range(0, len(target), config["router_batch_size"]):
            indices = permutation[start : start + config["router_batch_size"]]
            inputs = train["inputs"][indices].to(device=device, dtype=torch.float32)
            labels = target[indices].to(device).reshape(-1, 4, 4)
            rotation = random.randrange(4)
            inputs = torch.rot90(inputs, rotation, (-2, -1))
            labels = torch.rot90(labels, rotation, (-2, -1))
            if random.random() < 0.5:
                inputs, labels = inputs.flip(-1), labels.flip(-1)
            optimizer.zero_grad(set_to_none=True)
            predicted = model(inputs)
            loss = nn.functional.smooth_l1_loss(predicted, labels.reshape(-1, 16))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite router loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(indices)
        scheduler.step()
        rankings = predict_scores(model, val["inputs"], device)
        metrics = evaluate_orders(val, rankings, config["selection_budgets"])
        score = float(np.mean([m["f1"] for m in metrics.values()]))
        record = {
            "epoch": epoch + 1,
            "training_huber": total / len(target),
            "validation_mean_f1": score,
            "seconds": time.perf_counter() - begin,
            **{f"val_f1_k{k}": metric["f1"] for k, metric in metrics.items()},
        }
        history = output / "router_history.csv"
        exists = history.exists()
        with history.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(record))
            if not exists:
                writer.writeheader()
            writer.writerow(record)
        if score > best:
            best = score
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch + 1,
                    "validation_score": score,
                    "experiment": metadata,
                },
                output / "best_router.pt",
            )
        if epoch % 5 == 0 or epoch == config["router_epochs"] - 1:
            print(json.dumps(record), flush=True)
    digest = hashlib.sha256((output / "best_router.pt").read_bytes()).hexdigest()
    (output / "frozen_router.json").write_text(
        json.dumps({"sha256": digest, "selection_score": best, "test_accessed": False}, indent=2)
    )
    print(f"Router training complete; best validation score {best:.6f}", flush=True)


if __name__ == "__main__":
    main()
