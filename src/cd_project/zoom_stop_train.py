"""Retrain usefulness probabilities on replayed partial-inspection states."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .zoom import utility
from .zoom_train import load_cache
from .zoom_stop import StoppingRouter, state_input


def load_feedback(config, split, names):
    root = Path(config["feedback_root"]) / split
    manifest = json.loads((root / "manifest.json").read_text())
    if names != manifest["names"]:
        raise ValueError("Feedback/cache scene order differs")
    return torch.from_numpy(np.stack([np.load(root / f"{Path(name).stem}.npy") for name in names]))


def random_visited(batch_size, generator, count=None):
    counts = (
        torch.randint(0, 16, (batch_size,), generator=generator)
        if count is None
        else torch.full((batch_size,), count)
    )
    ranks = torch.rand(batch_size, 16, generator=generator).argsort(1).argsort(1)
    return ranks < counts[:, None]


@torch.inference_mode()
def validation_logits(model, data, feedback, config, device):
    model.eval()
    generator = torch.Generator().manual_seed(config["seed"] + 100)
    logits, scene_indices, tile_indices = [], [], []
    for count in config["validation_visited_counts"]:
        visited = random_visited(len(data["names"]), generator, count)
        for start in range(0, len(visited), config["batch_size"]):
            end = min(start + config["batch_size"], len(visited))
            seen = visited[start:end].to(device)
            inputs = state_input(
                data["inputs"][start:end].to(device=device, dtype=torch.float32),
                feedback[start:end].to(device=device, dtype=torch.float32),
                seen,
            )
            predicted, _ = model(inputs)
            available = ~seen
            logits.append(predicted[available].cpu())
            coordinates = torch.nonzero(~visited[start:end])
            scene_indices.append(coordinates[:, 0] + start)
            tile_indices.append(coordinates[:, 1])
    return torch.cat(logits), torch.cat(scene_indices), torch.cat(tile_indices)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/zoom_stopping.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "best_router.pt").exists():
        raise FileExistsError("Choose a new output to preserve the previous stopping run")
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    previous = torch.load(config["initial_router"], map_location="cpu", weights_only=False)
    old_experiment = previous["experiment"]
    train = load_cache(config["cache_root"], "train", 445)
    val = load_cache(config["cache_root"], "val", 64)
    train_feedback = load_feedback(config, "train", train["names"])
    val_feedback = load_feedback(config, "val", val["names"])
    provenance = json.loads((Path(config["feedback_root"]) / "provenance.json").read_text())
    if provenance["detector_sha256"] != old_experiment["provenance"]["checkpoint_sha256"]:
        raise ValueError("Feedback uses a different detector")
    reference = old_experiment["reference_f1"]
    gain = utility(train["coarse"], train["fine"], reference).astype(np.float32)
    val_gain = utility(val["coarse"], val["fine"], reference).astype(np.float32)
    target = torch.from_numpy((gain > config["minimum_useful_gain"]).astype(np.float32))
    val_target = torch.from_numpy((val_gain > config["minimum_useful_gain"]).astype(np.float32))
    mean, std = float(gain.mean()), max(float(gain.std()), 1e-6)
    normalized = torch.from_numpy((gain - mean) / std)
    model = StoppingRouter().to(device)
    model.initialize(previous["model"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"])
    generator = torch.Generator().manual_seed(config["seed"])
    best = float("inf")
    metadata = {
        "config": config,
        "feedback_provenance": provenance,
        "previous_router_sha256": hashlib.sha256(
            Path(config["initial_router"]).read_bytes()
        ).hexdigest(),
        "reference_f1": reference,
        "target_mean": mean,
        "target_std": std,
        "training_useful_fraction": float(target.mean()),
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_scenes": 445,
        "validation_scenes": 64,
        "test_used": False,
    }
    (output / "experiment.json").write_text(json.dumps(metadata, indent=2))
    for epoch in range(config["epochs"]):
        begin = time.perf_counter()
        model.train()
        permutation = torch.randperm(len(target), generator=generator)
        total = 0.0
        for start in range(0, len(target), config["batch_size"]):
            indices = permutation[start : start + config["batch_size"]]
            seen_cpu = random_visited(len(indices), generator)
            seen = seen_cpu.to(device)
            inputs = state_input(
                train["inputs"][indices].to(device=device, dtype=torch.float32),
                train_feedback[indices].to(device=device, dtype=torch.float32),
                seen,
            )
            labels = target[indices].to(device).reshape(-1, 4, 4)
            gains = normalized[indices].to(device).reshape(-1, 4, 4)
            available = (~seen).reshape(-1, 4, 4)
            rotation = random.randrange(4)
            inputs = torch.rot90(inputs, rotation, (-2, -1))
            labels, gains, available = [
                torch.rot90(t, rotation, (-2, -1)) for t in (labels, gains, available)
            ]
            if random.random() < 0.5:
                inputs = inputs.flip(-1)
                labels, gains, available = [t.flip(-1) for t in (labels, gains, available)]
            labels, gains, available = [t.reshape(-1, 16) for t in (labels, gains, available)]
            optimizer.zero_grad(set_to_none=True)
            logits, predicted_gain = model(inputs)
            bce = F.binary_cross_entropy_with_logits(logits[available], labels[available])
            auxiliary = F.smooth_l1_loss(predicted_gain[available], gains[available])
            loss = bce + config["utility_auxiliary_weight"] * auxiliary
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite stopping-router loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            total += loss.item() * len(indices)
        scheduler.step()
        logits, scenes, tiles = validation_logits(model, val, val_feedback, config, device)
        labels = val_target[scenes, tiles]
        bce = F.binary_cross_entropy_with_logits(logits, labels).item()
        brier = ((logits.sigmoid() - labels) ** 2).mean().item()
        record = {
            "epoch": epoch + 1,
            "train_loss": total / len(target),
            "validation_bce": bce,
            "validation_brier": brier,
            "seconds": time.perf_counter() - begin,
        }
        history = output / "training.csv"
        exists = history.exists()
        with history.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(record))
            if not exists:
                writer.writeheader()
            writer.writerow(record)
        if bce < best:
            best = bce
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch + 1,
                    "validation_bce": bce,
                    "experiment": metadata,
                },
                output / "best_router.pt",
            )
        if epoch % 5 == 0 or epoch == config["epochs"] - 1:
            print(json.dumps(record), flush=True)
    print("Stopping router training complete", flush=True)


if __name__ == "__main__":
    main()
