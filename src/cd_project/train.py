"""Train/validate BIT without touching test data. Run with python -m cd_project.train."""

import argparse
import csv
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import ChangeDataset
from .metrics import confusion, scores
from .model import build_model, UPSTREAM_COMMIT


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def save_json(path, state):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2))
    os.replace(temporary, path)


def run_epoch(
    model,
    loader,
    device,
    optimizer=None,
    scaler=None,
    amp=False,
    limit=0,
    progress_path=None,
    epoch=None,
    phase=None,
    log_interval=100,
    progress_context=None,
):
    training = optimizer is not None
    model.train(training)
    matrix = torch.zeros((2, 2), dtype=torch.int64, device=device)
    total_loss, total = 0.0, 0
    begin = time.perf_counter()
    phase = phase or ("train" if training else "eval")
    total_batches = min(len(loader), limit) if limit else len(loader)
    with torch.set_grad_enabled(training):
        for step, (a, b, target, _) in enumerate(loader):
            if limit and step >= limit:
                break
            a, b, target = [t.to(device, non_blocking=True) for t in (a, b, target)]
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(a, b)
                loss = torch.nn.functional.cross_entropy(logits, target)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at batch {step}")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            matrix += confusion(logits.detach().argmax(1), target)
            total_loss += loss.detach().item() * a.shape[0]
            total += a.shape[0]
            if step % log_interval == 0 or step + 1 == total_batches:
                current = {"loss": total_loss / total, **scores(matrix.cpu())}
                print(
                    f"  {phase} batch {step+1}/{total_batches} loss={current['loss']:.4f} "
                    f"P={current['precision']:.4f} R={current['recall']:.4f} "
                    f"F1={current['f1']:.4f} IoU={current['iou']:.4f}",
                    flush=True,
                )
                if progress_path is not None:
                    progress = {
                        **(progress_context or {}),
                        "epoch": epoch,
                        "phase": phase,
                        "batch": step + 1,
                        "total_batches": total_batches,
                        "elapsed_seconds": time.perf_counter() - begin,
                        "running_metrics": current,
                    }
                    if device.type == "cuda":
                        progress["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 1024**2
                    save_json(progress_path, progress)
    if not total:
        raise RuntimeError("No batches processed")
    return {"loss": total_loss / total, **scores(matrix.cpu())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument(
        "--limit-batches", type=int, default=0, help="Debug only; restricts train and val"
    )
    parser.add_argument(
        "--overfit", type=int, default=0, help="Debug only; fixed train subset, no augmentation"
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    for key, value in (
        ("output", str(args.output) if args.output else None),
        ("epochs", args.epochs),
        ("batch_size", args.batch_size),
        ("num_workers", args.workers),
    ):
        if value is not None:
            config[key] = value
    config.update(debug_limit_batches=args.limit_batches, overfit_samples=args.overfit)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config["amp"] = config["amp"] and device.type == "cuda"
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "last.pt").exists() and not args.resume:
        raise FileExistsError(f"Use --resume or choose a different output: {output}")
    if args.resume:
        previous = json.loads((output / "config.json").read_text())
        if config != previous:
            raise ValueError("Resume configuration differs from saved config")
    (output / "config.json").write_text(json.dumps(config, indent=2))
    metadata = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "upstream_commit": UPSTREAM_COMMIT,
        "backbone_initialization": "ImageNet restored after upstream initialization",
    }
    (output / "environment.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)
    if config.get("dataset_mode") == "full_image":
        from .full_data import FullSceneDataset

        if args.overfit:
            raise ValueError("The crop overfit diagnostic is not a full-scene mode")
        train = FullSceneDataset(config["data_root"], "train", augment=config["augment"])
        val = FullSceneDataset(config["data_root"], "val")
        if set(train.names) & set(val.names):
            raise ValueError("Scene names overlap between train and validation")
        save_json(output / "scene_splits.json", {"train": train.names, "val": val.names})
        metadata.update(
            dataset_mode="full_image",
            input_size=1024,
            train_examples=len(train),
            validation_examples=len(val),
            initialization="ImageNet; no crop-model checkpoint used",
        )
        save_json(output / "environment.json", metadata)
        print(
            f"Full scenes: train={len(train)}, val={len(val)}, size=1024, no resizing/cropping",
            flush=True,
        )
    else:
        train = ChangeDataset(
            config["data_root"], "train", augment=config["augment"] and not args.overfit
        )
        val = ChangeDataset(config["data_root"], "val")
    if args.overfit:
        import csv as csv_module

        with (Path(config["data_root"]) / "manifest.csv").open() as stream:
            rows = [r for r in csv_module.DictReader(stream) if r["split"] == "train"]
        positive = [r["name"] for r in rows if int(r["changed_pixels"]) > 1000]
        negative = [r["name"] for r in rows if int(r["changed_pixels"]) == 0]
        count = args.overfit // 2
        train.names = positive[:count] + negative[: args.overfit - count]
        if len(train.names) != args.overfit:
            raise ValueError("Not enough positive/negative training samples")
        # Overfit diagnostic measures recovery of the exact training examples.
        val = ChangeDataset(config["data_root"], "train", names=train.names)
    generator = torch.Generator().manual_seed(seed)
    common = dict(
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        persistent_workers=False,
    )
    train_loader = DataLoader(train, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val, shuffle=False, **common)
    model = build_model(config).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config["learning_rate"],
        momentum=config["momentum"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: 1 - epoch / (config["epochs"] + 1)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=config["amp"])
    start, best = 0, -1.0
    best_epoch, stale_epochs = 0, 0
    if args.resume:
        state = torch.load(output / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start, best = state["epoch"] + 1, state["best_f1"]
        best_epoch = state.get("best_epoch", 0)
        stale_epochs = state.get("stale_epochs", 0)
        random.setstate(state["rng_python"])
        np.random.set_state(state["rng_numpy"])
        torch.set_rng_state(state["rng_torch"].cpu())
        generator.set_state(state["rng_loader"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([s.cpu() for s in state["rng_cuda"]])
        # Remove a partially logged epoch after an interrupted atomic checkpoint.
        history = output / "metrics.csv"
        if history.exists():
            with history.open(newline="") as stream:
                reader = csv.DictReader(stream)
                fields, rows = reader.fieldnames, [r for r in reader if int(r["epoch"]) <= start]
            with history.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
    final_state = "completed"
    last_completed = start
    save_json(
        output / "status.json",
        {
            "state": "training",
            "epoch": start,
            "maximum_epochs": config["epochs"],
            "best_epoch": best_epoch,
            "best_val_f1": best if best >= 0 else None,
        },
    )
    for epoch in range(start, config["epochs"]):
        begin = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch + 1}/{config['epochs']} lr={lr:.6g}", flush=True)
        progress_args = dict(
            progress_path=output / "progress.json",
            epoch=epoch + 1,
            log_interval=config.get("log_interval", 100),
        )
        train_scores = run_epoch(
            model,
            train_loader,
            device,
            optimizer,
            scaler,
            config["amp"],
            args.limit_batches,
            phase="train",
            progress_context={"maximum_epochs": config["epochs"]},
            **progress_args,
        )
        val_scores = run_epoch(
            model,
            val_loader,
            device,
            amp=config["amp"],
            limit=args.limit_batches,
            phase="val",
            progress_context={"maximum_epochs": config["epochs"], "train_metrics": train_scores},
            **progress_args,
        )
        scheduler.step()
        improved = val_scores["f1"] > best
        best = max(best, val_scores["f1"])
        if improved:
            best_epoch, stale_epochs = epoch + 1, 0
        else:
            stale_epochs += 1
        record = {
            "epoch": epoch + 1,
            "lr": lr,
            "seconds": time.perf_counter() - begin,
            **{f"train_{k}": v for k, v in train_scores.items()},
            **{f"val_{k}": v for k, v in val_scores.items()},
        }
        if device.type == "cuda":
            record["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 1024**2
        print(json.dumps(record), flush=True)
        history = output / "metrics.csv"
        exists = history.exists()
        with history.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(record))
            if not exists:
                writer.writeheader()
            writer.writerow(record)
        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_f1": best,
            "config": config,
            "best_epoch": best_epoch,
            "stale_epochs": stale_epochs,
            "rng_python": random.getstate(),
            "rng_numpy": np.random.get_state(),
            "rng_torch": torch.get_rng_state(),
            "rng_loader": generator.get_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }
        if improved:
            save_checkpoint(output / "best.pt", state)
        save_checkpoint(output / "last.pt", state)
        last_completed = epoch + 1
        save_json(
            output / "status.json",
            {
                "state": "training",
                "epoch": last_completed,
                "maximum_epochs": config["epochs"],
                "best_epoch": best_epoch,
                "best_val_f1": best,
                "epochs_without_improvement": stale_epochs,
                "last_metrics": record,
            },
        )
        patience = config.get("early_stopping_patience", 0)
        if (
            patience
            and stale_epochs >= patience
            and last_completed >= config.get("early_stopping_min_epochs", 0)
        ):
            final_state = "early_stopped"
            print(
                f"Early stop after {stale_epochs} epochs without improved validation F1", flush=True
            )
            break
    save_json(
        output / "status.json",
        {
            "state": final_state,
            "epoch": last_completed,
            "maximum_epochs": config["epochs"],
            "best_epoch": best_epoch,
            "best_val_f1": best,
            "epochs_without_improvement": stale_epochs,
            **({"last_metrics": record} if last_completed > start else {}),
        },
    )


if __name__ == "__main__":
    main()
