# Building change detection with learned batched zoom

The single main report is [REPORT_RU.md](reports/main/REPORT_RU.md). It covers the dataset, BIT architecture, learned zoom selector, final accuracy/runtime results and real predictions. Its figures and frozen result summary are under `reports/main/assets/`.

## Predict

Use aligned 1024x1024 RGB images. The selector runs once, then all selected regions are processed together in one fine batch, up to sixteen.

```powershell
.\.venv\Scripts\python.exe -m cd_project.zoom_batch_predict --before reports/main/assets/example_before.png --after reports/main/assets/example_after.png --output runs/batch_prediction
```

Outputs: `mask.png`, `selected_regions.jpg`, `prediction.json`. Ground truth is not required. The validated usefulness threshold is 0.25; `--threshold 0` selects all sixteen regions.

## Main artifacts

- `artifacts/models/bit_best.pt`: frozen BIT detector, epoch 28.
- `artifacts/models/zoom_selector.pt`: trained selector, epoch 61.
- `runs/zoom_batch_stopping/policy.json`: frozen batched-inference policy.
- `runs/zoom_batch_stopping/test_results.json`: complete final evaluation record.
- `data/LEVIR_CD/manifest.csv`: split and crop provenance.
- `requirements-lock.txt`: installed dependency versions.

Keep the included checkpoint and policy files in `runs/` at their original paths. The repository also includes final test metrics, a validation threshold sweep, and the whole-image timing benchmark. The LEVIR-CD dataset is downloaded separately. Selected scenes in the report and paper illustrate the model inputs and outputs.

## Rebuild the report and check the project

```powershell
.\.venv\Scripts\python.exe scripts/build_main_report.py
.\.venv\Scripts\python.exe -m pytest tests -q
```

Dataset: [LEVIR-CD](https://justchenhao.github.io/LEVIR/). Backbone architecture source: [official BIT repository](https://github.com/justchenhao/BIT_CD). Academic dataset usage follows the authors' terms. The [Overleaf source](overleaf_ieee_template/main.tex) builds with `main.tex` as the main document. The [current PDF](overleaf_ieee_template/main.pdf) is a draft with placeholders for the second dataset and unfinished sections.

## Full-image training experiment

Train on original 1024x1024 pairs without cropping/resizing, batch=1, AMP. Configuration: `configs/full_image.json`. Initialize from ImageNet as in the crop baseline; no crop-trained checkpoint is used. Maximum 200 epochs, with early stopping after 20 epochs without improved validation F1, starting no earlier than epoch 30. Outputs are separate under `runs/full_image_seed42/`. The current main report remains a record of the completed crop/zoom experiments until this run is evaluated.

```powershell
.\scripts\start_full_image.ps1
.\scripts\watch_training.ps1
```

The monitor refreshes every five seconds and shows batch progress, train/validation loss, precision, recall, F1, IoU, best checkpoint epoch and allocated GPU memory. Current-phase metrics are cumulative; the other split shows the latest available epoch. Ctrl+C closes only the monitor. Raw live log: `Get-Content runs/full_image_seed42/stdout.log -Tail 20 -Wait`. Resume an interrupted training run with `.\scripts\start_full_image.ps1 -Resume`.

`best.pt` selects maximum validation F1; `last.pt` stores optimizer, scheduler, scaler and RNG states. Test metrics and full-image inference timing are evaluated after training.
