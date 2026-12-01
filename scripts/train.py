"""Train the detector and region selectors in a new, self-contained run directory."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def experiment_configs(output: Path, checkpoint: Path | None = None) -> dict[str, dict]:
    """Derive seed-42 configurations without modifying the released experiments."""
    configs = {
        name: json.loads((ROOT / "configs" / filename).read_text())
        for name, filename in (
            ("detector", "baseline.json"),
            ("adaptive", "adaptive_zoom.json"),
            ("stopping", "zoom_stopping.json"),
        )
    }
    detector = checkpoint or output / "detector" / "best.pt"
    configs["detector"]["output"] = str(output / "detector")
    configs["adaptive"].update(
        checkpoint=str(detector),
        cache_root=str(output / "cache"),
        output=str(output / "adaptive"),
    )
    configs["stopping"].update(
        detector_checkpoint=str(detector),
        initial_router=str(output / "adaptive/best_router.pt"),
        cache_root=str(output / "cache"),
        feedback_root=str(output / "feedback"),
        output=str(output / "stopping"),
    )
    return configs


def training_commands(output: Path, stage: str) -> list[list[str]]:
    """Return the ordered training and validation-only calibration commands."""
    config = output / "configs"
    commands = []
    if stage in {"all", "detector"}:
        commands.append(["cd_project.train", "--config", str(config / "detector.json")])
    if stage in {"all", "selectors"}:
        for module, config_name in (
            ("zoom_cache", "adaptive"),
            ("zoom_train", "adaptive"),
            ("zoom_stop_cache", "stopping"),
            ("zoom_stop_train", "stopping"),
            ("zoom_stop_evaluate", "stopping"),
            ("zoom_batch_calibrate", "stopping"),
        ):
            command = [f"cd_project.{module}", "--config", str(config / f"{config_name}.json")]
            if module == "zoom_batch_calibrate":
                command.extend(["--output", str(output / "batched")])
            commands.append(command)
    return commands


def main() -> None:
    """Run all stages, or print the commands with --dry-run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/reproduce_seed42"))
    parser.add_argument("--stage", choices=["all", "detector", "selectors"], default="all")
    parser.add_argument("--detector-checkpoint", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    checkpoint = args.detector_checkpoint.resolve() if args.detector_checkpoint else None
    if checkpoint and args.stage != "selectors":
        parser.error("--detector-checkpoint is for --stage selectors")
    if args.stage == "selectors" and checkpoint is None:
        checkpoint = ROOT / "artifacts/models/bit_best.pt"
    configs = experiment_configs(output, checkpoint)
    commands = training_commands(output, args.stage)
    if args.dry_run:
        print(json.dumps({"configs": configs, "commands": commands}, indent=2))
        return
    if output.exists():
        raise FileExistsError(f"Choose a new --output directory: {output}")
    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not (ROOT / "data/LEVIR_CD/list/train.txt").is_file():
        raise FileNotFoundError("Run python scripts/setup_data.py first")
    config_dir = output / "configs"
    config_dir.mkdir(parents=True)
    for name, config in configs.items():
        (config_dir / f"{name}.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for index, command in enumerate(commands, 1):
        log = output / f"{index:02d}_{command[0].split('.')[-1]}.log"
        print(f"Running {command[0]}; log: {log}", flush=True)
        with log.open("w", encoding="utf-8") as stream:
            subprocess.run(
                [sys.executable, "-u", "-m", *command],
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
    print(f"Training complete: {output}")


if __name__ == "__main__":
    main()
