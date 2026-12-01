"""Quick isolated CUDA training-memory comparison; never saves model updates."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def measure(size, batch):
    import torch
    from cd_project.model import build_model

    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda")
    checkpoint = torch.load(
        ROOT / "artifacts/models/bit_best.pt", map_location="cpu", weights_only=False
    )
    model = build_model(checkpoint["config"]).to(device).train()
    model.load_state_dict(checkpoint["model"])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=0.0005)
    scaler = torch.amp.GradScaler("cuda")
    a = torch.randn(batch, 3, size, size, device=device)
    b = torch.randn_like(a)
    target = torch.randint(0, 2, (batch, size, size), device=device)

    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            prediction = model(a, b)
            loss = torch.nn.functional.cross_entropy(prediction, target)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite profiling loss")
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    # First pass initializes kernels, gradients and SGD momentum buffers.
    step()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    step()
    torch.cuda.synchronize()
    result = {
        "size": size,
        "batch": batch,
        "pixels_per_temporal_image_batch": batch * size * size,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
        "step_seconds": time.perf_counter() - begin,
        "gpu": torch.cuda.get_device_name(),
        "amp": True,
        "optimizer": "SGD momentum=0.9",
        "status": "ok",
    }
    print("PROFILE_JSON=" + json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int)
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    if args.size:
        measure(args.size, args.batch)
        return
    results = []
    for size, batch in [(256, 1), (256, 8), (256, 16), (1024, 1)]:
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--size",
            str(size),
            "--batch",
            str(batch),
        ]
        process = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
        entries = [line for line in process.stdout.splitlines() if line.startswith("PROFILE_JSON=")]
        if process.returncode == 0 and entries:
            result = json.loads(entries[-1].split("=", 1)[1])
        else:
            result = {
                "size": size,
                "batch": batch,
                "status": "failed",
                "error": process.stderr[-2500:] or process.stdout[-2500:],
            }
        results.append(result)
        print(json.dumps(result), flush=True)
    output = ROOT / "runs/memory_profile"
    output.mkdir(parents=True, exist_ok=True)
    (output / "training_memory.json").write_text(
        json.dumps(
            {
                "results": results,
                "protocol": "Separate process per case; frozen checkpoint copied into train mode; synthetic inputs; one warm-up + one measured forward/backward/SGD step; no checkpoint saved; PyTorch peak memory excludes other applications and CUDA driver context.",
            },
            indent=2,
        )
    )
    print(output / "training_memory.json", flush=True)


if __name__ == "__main__":
    main()
