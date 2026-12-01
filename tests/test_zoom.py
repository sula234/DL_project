import numpy as np
import pytest
import torch

from cd_project.zoom import (
    to_tiles,
    from_tiles,
    confusion_by_tile,
    selected_counts,
    order_regions,
    matrix_scores,
    utility,
    ZoomRouter,
)


def test_tile_geometry_and_replacement():
    image = np.arange(1024 * 1024, dtype=np.int32).reshape(1024, 1024)
    tiles = to_tiles(image)
    assert np.array_equal(tiles[6], image[256:512, 512:768])
    assert np.array_equal(from_tiles(tiles), image)
    rgb = np.stack([image] * 3, axis=-1)
    assert np.array_equal(from_tiles(to_tiles(rgb)), rgb)


def test_budget_endpoints_and_one_region():
    target = np.zeros((1024, 1024), dtype=np.uint8)
    target[256:512, 512:768] = 1
    coarse = confusion_by_tile(np.zeros_like(target), target)
    fine = confusion_by_tile(target, target)
    order = order_regions(np.eye(1, 16, 6)[0])
    assert np.array_equal(selected_counts(coarse, fine, order, 0), coarse.sum(0))
    assert np.array_equal(selected_counts(coarse, fine, order, 16), fine.sum(0))
    assert matrix_scores(selected_counts(coarse, fine, order, 1))["f1"] == 1
    assert order_regions(utility(coarse, fine, 0.5))[0] == 6
    with pytest.raises(ValueError):
        selected_counts(coarse, fine, np.zeros(16, dtype=int), 2)


def test_router_has_one_score_per_region():
    model = ZoomRouter().eval()
    with torch.inference_mode():
        result = model(torch.zeros(2, 8, 256, 256))
    assert result.shape == (2, 16)
    assert torch.isfinite(result).all()
