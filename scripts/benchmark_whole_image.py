"""Compare whole-frame, tiled and selected-batch inference without scoring masks."""

import argparse
import io
import json
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
import torch

from cd_project.model import build_model
from cd_project.zoom import image_tensor, probabilities, full_predict, scene_names
from cd_project.zoom_batch import load_batch_models, live_batched


@torch.inference_mode()
def whole_frame(model, a, b, device):
    p = probabilities(model, image_tensor(a)[None], image_tensor(b)[None], device)[0]
    mask = (p > 0.5).cpu().numpy().astype(np.uint8)
    if mask.shape != (1024, 1024):
        raise AssertionError(mask.shape)
    return mask


def synchronize():
    torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda")
    detector, selector, policy = load_batch_models(device)
    full_path = ROOT / "runs/full_image_seed42/best.pt"
    checkpoint = torch.load(full_path, map_location="cpu", weights_only=False)
    full_model = build_model(checkpoint["config"]).to(device).eval()
    full_model.load_state_dict(checkpoint["model"])
    methods = [
        "whole_1024_full_checkpoint",
        "whole_1024_original_checkpoint",
        "all_16_crops_batch16",
        "selected_batch_zoom",
    ]
    timings = {method: [] for method in methods}
    scene_results = []

    def invoke(method, a, b):
        if method == "whole_1024_full_checkpoint":
            return whole_frame(full_model, a, b, device), 1
        if method == "whole_1024_original_checkpoint":
            return whole_frame(detector, a, b, device), 1
        if method == "all_16_crops_batch16":
            return full_predict(detector, a, b, device, batch_size=16), 16
        mask, selected, _ = live_batched(
            detector, selector, a, b, policy["threshold"], device, temperature=policy["temperature"]
        )
        return mask, len(selected)

    with zipfile.ZipFile(ROOT / "data/archives/test.zip") as archive:
        names = scene_names(archive)[: args.scenes]

        def read_pair(name):
            images = []
            for folder in ("A", "B"):
                with Image.open(io.BytesIO(archive.read(f"{folder}/{name}"))) as image:
                    images.append(image.convert("RGB"))
            return images

        a, b = read_pair(names[0])
        for method in methods:
            for _ in range(3):
                invoke(method, a, b)
        synchronize()
        torch.cuda.reset_peak_memory_stats()
        for index, name in enumerate(names):
            a, b = read_pair(name)
            per_scene = {"name": name}
            order = methods[index % len(methods) :] + methods[: index % len(methods)]
            for method in order:
                synchronize()
                begin = time.perf_counter()
                mask, regions = invoke(method, a, b)
                synchronize()
                elapsed = time.perf_counter() - begin
                timings[method].append(elapsed)
                per_scene[method] = {"seconds": elapsed, "regions": regions}
                del mask
            scene_results.append(per_scene)
            if index % 20 == 0:
                print(f"Timed {index+1}/{len(names)} scenes", flush=True)
    records = [
        {
            "method": method,
            "mean_ms": float(np.mean(values)) * 1000,
            "median_ms": float(np.median(values)) * 1000,
            "p90_ms": float(np.percentile(values, 90)) * 1000,
            "std_ms": float(np.std(values)) * 1000,
            "scenes": len(values),
        }
        for method, values in timings.items()
    ]
    result = {
        "records": records,
        "gpu": torch.cuda.get_device_name(),
        "amp": True,
        "full_checkpoint_epoch": checkpoint["epoch"] + 1,
        "full_checkpoint": str(full_path.relative_to(ROOT)),
        "timing_scope": "Warm end-to-end inference: preloaded PIL pair -> normalization/crop preparation -> GPU transfer/model(s)/softmax -> CPU binary mask. Synchronized CUDA, rotated method order, three warmups per method. Excludes ZIP I/O, model loading and all accuracy calculations.",
        "quality_evaluated": False,
        "mean_selected_zooms": float(
            np.mean([s["selected_batch_zoom"]["regions"] for s in scene_results])
        ),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "per_scene": scene_results,
    }
    output = ROOT / "runs/whole_image_timing"
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "per_scene"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
