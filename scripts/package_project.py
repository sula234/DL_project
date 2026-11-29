"""Build a compact runnable ZIP using an explicit inclusion list."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def build(destination, smoke=True):
    files = set()
    for folder in ("cd_project", "scripts", "configs", "tests"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and path.suffix in (".py", ".ps1", ".json") and "__pycache__" not in path.parts:
                files.add(path.relative_to(ROOT))
    for path in (ROOT / "reports/main").rglob("*"):
        if path.is_file():
            files.add(path.relative_to(ROOT))
    for path in (ROOT / "third_party/BIT_CD").rglob("*.py"):
        if ".git" not in path.parts and "__pycache__" not in path.parts:
            files.add(path.relative_to(ROOT))
    required = [
        "requirements.txt", "requirements-lock.txt", ".gitignore", "upstream_compatibility.patch",
        "ZOOM_BATCH_PROTOCOL.md", "third_party/BIT_CD/README.md",
        "artifacts/models/bit_best.pt", "artifacts/models/zoom_selector.pt",
        "artifacts/metrics/baseline_test.json",
        "runs/adaptive_zoom/best_router.pt",
        "runs/zoom_stopping/best_router.pt", "runs/zoom_stopping/policy.json",
        "runs/zoom_stopping/experiment.json",
        "runs/zoom_batch_stopping/policy.json", "runs/zoom_batch_stopping/test_results.json",
    ]
    for name in required:
        path = ROOT / name
        if not path.is_file():
            raise FileNotFoundError(path)
        files.add(Path(name))
    readme = """# Building change detection with learned batched zoom

Main report: [REPORT_RU.md](reports/main/REPORT_RU.md).

This package includes project source, tests, configurations, the final report and figures, trained detector/selector weights, required policies, and final metrics. It excludes the Python environment, dataset archives/images, caches, logs, temporary predictions, historical report/checkpoint snapshots, and vendor Git metadata/demo images.

## Setup (Python 3.10, Windows PowerShell)

Open a terminal in the extracted DL_project directory:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt
```

Dependency installation needs internet. The BIT implementation may also download generic ImageNet backbone initialization weights on its first run before restoring the included trained detector. CUDA wheels are pinned in requirements.txt; CPU execution is possible but slower.

## Predict without downloading the dataset

```powershell
.\\.venv\\Scripts\\python.exe -m cd_project.zoom_batch_predict --before reports/main/assets/example_before.png --after reports/main/assets/example_after.png --output prediction
```

Use aligned 1024x1024 RGB images. The selector scores sixteen regions once, and qualifying regions are processed in one batch. Outputs: mask.png, selected_regions.jpg, prediction.json. Ground truth is not needed. The validated usefulness threshold is 0.25; --threshold 0 selects all sixteen regions.

The small runs/ folders contain only required model/policy files and final measurements, not training logs or caches. Keep their paths: the current loaders use them. The original BIT detector is artifacts/models/bit_best.pt. The main report and all of its images can be read without installing Python.

## Data and tests

Data is not included. Training, full evaluation, and report regeneration require downloading/preparing LEVIR-CD:

```powershell
.\\.venv\\Scripts\\python.exe scripts/download_data.py
.\\.venv\\Scripts\\python.exe scripts/prepare_data.py
.\\.venv\\Scripts\\python.exe -m pytest tests -q
```

Source for reproducing the experiments is included. Use a new output directory when retraining to preserve the supplied checkpoints. Some research stages require regenerated coarse/fine caches; these are intentionally excluded.

Source: https://github.com/justchenhao/BIT_CD (commit adcd7aea6f234586ffffdd4e9959404f96271711 with compatibility fixes). Dataset: https://justchenhao.github.io/LEVIR/. See the vendor README for its research/non-commercial code terms and the dataset page for usage terms.

PACKAGE_MANIFEST.json contains SHA-256 values for every included project file. The environment is not bundled.
"""
    manifest = {"package": "DL_project", "files": []}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for relative in sorted(files, key=lambda p: p.as_posix()):
            content = (ROOT / relative).read_bytes()
            archive.writestr("DL_project/" + relative.as_posix(), content)
            manifest["files"].append({"path": relative.as_posix(), "bytes": len(content),
                                      "sha256": hashlib.sha256(content).hexdigest()})
        encoded_readme = readme.encode("utf-8")
        archive.writestr("DL_project/README.md", encoded_readme)
        manifest["files"].append({"path": "README.md", "bytes": len(encoded_readme),
                                  "sha256": hashlib.sha256(encoded_readme).hexdigest()})
        archive.writestr("DL_project/PACKAGE_MANIFEST.json", json.dumps(manifest, indent=2))
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("ZIP integrity check failed")
        for entry in archive.namelist():
            parts = Path(entry).parts
            if any(part in {".venv", "__pycache__", ".pytest_cache", ".git", "data", "snapshots"} for part in parts):
                raise AssertionError(f"Unwanted package entry: {entry}")
            if entry.endswith((".pyc", ".log", ".zip")):
                raise AssertionError(entry)
        for item in manifest["files"]:
            if hashlib.sha256(archive.read("DL_project/"+item["path"])).hexdigest() != item["sha256"]:
                raise AssertionError(item["path"])
        if smoke:
            with tempfile.TemporaryDirectory(prefix="dl_project_zip_check_") as temporary:
                # The only recursively cleaned directory is this newly created,
                # bounded temporary directory; no user project files are moved.
                resolved = Path(temporary).resolve()
                if resolved.parent != Path(tempfile.gettempdir()).resolve() or not resolved.name.startswith("dl_project_zip_check_"):
                    raise RuntimeError("Unexpected temporary verification directory")
                for entry in archive.namelist():
                    if not entry.startswith("DL_project/") or ".." in Path(entry).parts:
                        raise ValueError("Unsafe archive member")
                archive.extractall(resolved)
                extracted = resolved / "DL_project"
                invocation = [sys.executable, "-m", "cd_project.zoom_batch_predict", "--before",
                              "reports/main/assets/example_before.png", "--after",
                              "reports/main/assets/example_after.png", "--output", "prediction"]
                subprocess.run(invocation, cwd=extracted, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                prediction = json.loads((extracted / "prediction/prediction.json").read_text())
                if prediction["selector_calls"] != 1 or prediction["ground_truth_required"]:
                    raise AssertionError("Extracted package prediction check failed")
    result = {"archive": str(destination), "size_mib": round(destination.stat().st_size/1024**2, 2),
              "project_files": len(manifest["files"]), "zip_crc_and_sha256_verified": True,
              "extracted_prediction_verified": smoke}
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "DL_project_clean.zip")
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()
    build(args.output, smoke=not args.skip_smoke)
