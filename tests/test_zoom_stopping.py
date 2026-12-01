import numpy as np
import torch

from cd_project.zoom_stop import next_region, state_input, StoppingRouter
from cd_project.zoom_stop import live_stopping
from cd_project.zoom_stop_evaluate import evaluate_threshold
from PIL import Image


def test_threshold_visited_and_cap():
    chances = np.linspace(0.1, 0.9, 16)
    visited = np.zeros(16, dtype=bool)
    assert next_region(chances, visited, 0.5) == 15
    visited[15] = True
    assert next_region(chances, visited, 0.5) == 14
    assert next_region(chances, visited, 0.95) is None
    assert next_region(chances, visited, 0.0, maximum_zooms=1) is None
    visited[:] = True
    assert next_region(chances, visited, 0.0) is None


def test_only_observed_feedback_is_visible():
    base = torch.zeros(1, 8, 256, 256)
    base[:, 6] = 0.2
    future_predictions = torch.ones(1, 256, 256)
    visited = torch.zeros(1, 16, dtype=torch.bool)
    state = state_input(base, future_predictions, visited)
    assert torch.all(state[:, 8] == 0.2)
    visited[0, 6] = True
    state = state_input(base, future_predictions, visited)
    assert torch.all(state[0, 8, 64:128, 128:192] == 1)
    assert torch.all(state[0, 8, :64, :64] == 0.2)
    assert state[:, 9].sum() == 64 * 64


def test_two_heads_have_one_value_per_tile():
    model = StoppingRouter().eval()
    with torch.inference_mode():
        logits, utility = model(torch.zeros(1, 10, 256, 256))
    assert logits.shape == utility.shape == (1, 16)


def test_threshold_stops_before_a_later_probability_rebound():
    coarse = np.tile(np.array([65536, 0, 0, 0]), (1, 16, 1))
    data = {"coarse": coarse, "fine": coarse.copy()}
    chances = np.array([[0.9, 0.3] + [0.95] * 14])
    result, budgets = evaluate_threshold(data, np.arange(16)[None], chances, 0.5)
    assert budgets.tolist() == [1]
    assert result["mean_zooms"] == 1


def test_live_stopping_executes_only_selected_tiles():
    class Detector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, a, b):
            self.calls += 1
            logits = torch.zeros(len(a), 2, 256, 256)
            logits[:, 1] = -2 if self.calls == 1 else 2
            return logits

    class Selector(torch.nn.Module):
        def forward(self, state):
            logits = torch.full((len(state), 16), -10.0)
            logits[:, 0], logits[:, 1] = 2, 1
            return logits, torch.zeros_like(logits)

    image = Image.new("RGB", (1024, 1024))
    detector = Detector()
    prediction, events, reason, _ = live_stopping(
        detector, Selector(), image, image, 0.5, torch.device("cpu")
    )
    assert detector.calls == 3  # one overview, exactly two fine inferences
    assert [event["tile"] for event in events] == [0, 1]
    assert reason == "usefulness_below_threshold"
    assert prediction[:256, :512].all()
    assert prediction[256:].sum() == 0
