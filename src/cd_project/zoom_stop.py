"""Stateful region usefulness probabilities and an explicit stopping policy."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .zoom import ZoomRouter, image_tensor, overview_inputs, probabilities, router_input


def load_stopping_models(config, device):
    import hashlib
    import json
    from pathlib import Path
    from .model import build_model

    root = Path(config["output"])
    policy = json.loads((root / "policy.json").read_text())
    checkpoint_path = root / "best_router.pt"
    if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != policy["router_sha256"]:
        raise ValueError("Stopping policy/checkpoint mismatch")
    selector_state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    detector_path = Path(config["detector_checkpoint"])
    if (
        hashlib.sha256(detector_path.read_bytes()).hexdigest()
        != selector_state["experiment"]["feedback_provenance"]["detector_sha256"]
    ):
        raise ValueError("Detector differs from training feedback")
    detector_state = torch.load(detector_path, map_location="cpu", weights_only=False)
    detector = build_model(detector_state["config"]).to(device).eval()
    detector.load_state_dict(detector_state["model"])
    selector = StoppingRouter().to(device).eval()
    selector.load_state_dict(selector_state["model"])
    return detector, selector, policy


class StoppingRouter(nn.Module):
    def __init__(self):
        super().__init__()
        original = ZoomRouter()
        layers = list(original.features.children())
        layers[0] = nn.Conv2d(10, 16, 3, stride=2, padding=1)
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.head = nn.Conv2d(64, 2, 1)

    def initialize(self, previous):
        weights = self.state_dict()
        for name, value in previous.items():
            if name.startswith("features.") and name != "features.0.weight":
                weights[name] = value
        weights["features.0.weight"].zero_()
        weights["features.0.weight"][:, :8] = previous["features.0.weight"]
        weights["head.weight"][1] = previous["head.weight"][0]
        weights["head.bias"][1] = previous["head.bias"][0]
        self.load_state_dict(weights)

    def forward(self, inputs):
        result = self.head(self.pool(self.features(inputs))).flatten(2)
        return result[:, 0], result[:, 1]


def state_input(base, fine_feedback, visited):
    """Only previously observed fine predictions enter the current state."""
    visited_map = (
        visited.reshape(-1, 1, 4, 4).float().repeat_interleave(64, -2).repeat_interleave(64, -1)
    )
    current = base[:, 6:7] * (1 - visited_map) + fine_feedback[:, None] * visited_map
    return torch.cat([base, current, visited_map], dim=1)


def next_region(probabilities_, visited, threshold, maximum_zooms=16):
    probabilities_ = np.asarray(probabilities_, dtype=np.float64).reshape(16)
    visited = np.asarray(visited, dtype=bool).reshape(16)
    if not 0 <= threshold <= 1 or maximum_zooms not in range(17):
        raise ValueError("Invalid threshold or zoom cap")
    if not np.isfinite(probabilities_).all() or np.any((probabilities_ < 0) | (probabilities_ > 1)):
        raise ValueError("Expected finite probabilities in [0,1]")
    if visited.sum() >= maximum_zooms or visited.all():
        return None
    scores = probabilities_.copy()
    scores[visited] = -np.inf
    choice = int(scores.argmax())
    return choice if scores[choice] >= threshold else None


@torch.inference_mode()
def live_stopping(
    detector, selector, a, b, threshold, device, maximum_zooms=16, capture=False, temperature=1.0
):
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    small_a, small_b = overview_inputs(a, b)
    p = probabilities(detector, small_a[None], small_b[None], device)[0]
    base = router_input(small_a.to(device), small_b.to(device), p).half().float()[None]
    current = base[:, 6].clone()
    visited = torch.zeros(1, 16, dtype=torch.bool, device=device)
    enlarged = F.interpolate(
        p[None, None], size=(1024, 1024), mode="bilinear", align_corners=False
    )[0, 0]
    prediction = (enlarged > 0.5).cpu().numpy().astype(np.uint8)
    frames = [prediction.copy()] if capture else []
    events = []
    stop_reason = "maximum_zooms"
    while int(visited.sum()) < maximum_zooms:
        logits, _ = selector(state_input(base, current, visited))
        chance = (logits[0] / temperature).sigmoid().cpu().numpy()
        choice = next_region(chance, visited[0].cpu().numpy(), threshold, maximum_zooms)
        if choice is None:
            stop_reason = "usefulness_below_threshold"
            break
        row, col = divmod(choice, 4)
        box = (col * 256, row * 256, (col + 1) * 256, (row + 1) * 256)
        fine = probabilities(
            detector, image_tensor(a.crop(box))[None], image_tensor(b.crop(box))[None], device
        )[0]
        prediction[row * 256 : (row + 1) * 256, col * 256 : (col + 1) * 256] = (
            (fine > 0.5).cpu().numpy()
        )
        feedback = F.avg_pool2d(fine[None, None], 4)[0, 0].half().float()
        current[0, row * 64 : (row + 1) * 64, col * 64 : (col + 1) * 64] = feedback
        visited[0, choice] = True
        events.append(
            {
                "step": len(events) + 1,
                "tile": choice,
                "predicted_usefulness_probability": float(chance[choice]),
            }
        )
        if capture:
            frames.append(prediction.copy())
    return prediction, events, stop_reason, frames
