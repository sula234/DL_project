# Saved experiment outputs

`metrics.csv` contains the final LEVIR-CD accuracy and latency table used in the paper. Accuracy comes from `metrics/batched_test.json`; latency comes from the separate three-warmup benchmark in `metrics/whole_image_timing.json`. Timing varies between runs and hardware. Quality is pooled over all 128 test scenes.

- `metrics/`: frozen test records, validation sweep and per-scene timing.
- `plots/`: segmentation examples, quality, latency and selection figures.
- `logs/`: detector and selector training histories, detector stdout and environment.
- `manifest.json`: source paths, seed and SHA-256 checksums of the checkpoints.
- `local/`: ignored directory for new evaluations and predictions.

The final detector is `artifacts/models/bit_best.pt` (epoch 28). Batched inference uses `runs/zoom_stopping/best_router.pt` (epoch 61), also supplied as `artifacts/models/zoom_selector.pt`. The initial router in `runs/adaptive_zoom/best_router.pt` is retained for provenance. Keep the policy files alongside the checkpoints.

WHU-CD figures are included from the final paper. Its Colab training workflow is in `notebooks/whu_cd_zoom_colab.ipynb`; final WHU-CD checkpoints and raw evaluation records are still to be supplied by Ramazan. The included LEVIR-CD weights do not reproduce those results.

Rebuild exports with `python scripts/export_results.py`. New evaluations use `python scripts/evaluate.py --output results/local/evaluation`.
