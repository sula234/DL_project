"""Check experiment isolation and the ordering of calibration stages."""

import importlib.util
from pathlib import Path


def load_train_script():
    spec = importlib.util.spec_from_file_location(
        "train_workflow", Path(__file__).parents[1] / "scripts/train.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_training_paths_are_isolated(tmp_path):
    train = load_train_script()
    output = tmp_path / "experiment"
    configs = train.experiment_configs(output)
    assert all(config["seed"] == 42 for config in configs.values())
    assert Path(configs["adaptive"]["checkpoint"]) == output / "detector/best.pt"
    assert Path(configs["stopping"]["initial_router"]) == output / "adaptive/best_router.pt"
    assert configs["adaptive"]["cache_root"] == configs["stopping"]["cache_root"]
    assert all(Path(config["output"]).is_relative_to(output) for config in configs.values())


def test_training_calibrates_on_validation_without_test_evaluation(tmp_path):
    train = load_train_script()
    commands = train.training_commands(tmp_path, "all")
    assert commands[0][0] == "cd_project.train"
    assert commands[-2][0] == "cd_project.zoom_stop_evaluate"
    assert commands[-1][0] == "cd_project.zoom_batch_calibrate"
    assert all("test" not in command for command in commands)
    assert train.training_commands(tmp_path, "detector") == commands[:1]
    assert train.training_commands(tmp_path, "selectors") == commands[1:]
