"""Construct the pinned BIT detector and optional ImageNet initialization."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

UPSTREAM = Path(__file__).resolve().parents[2] / "third_party" / "BIT_CD"
UPSTREAM_COMMIT = "adcd7aea6f234586ffffdd4e9959404f96271711"
sys.path.insert(0, str(UPSTREAM))
from models.networks import define_G
from models.resnet import model_urls


def build_model(config: dict) -> torch.nn.Module:
    """Build BIT and optionally restore its ImageNet backbone after upstream init."""
    model = define_G(SimpleNamespace(net_G=config["model"]), gpu_ids=[])
    # Upstream init_net resets the already-loaded backbone. Restore ImageNet
    # weights explicitly and record this choice in every experiment config.
    if config.get("imagenet_backbone", True):
        weights = torch.hub.load_state_dict_from_url(model_urls["resnet18"], check_hash=True)
        model.resnet.load_state_dict(weights)
    return model
