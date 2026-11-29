# Adaptive zoom experiment

This extends the completed BIT baseline. The detector remains frozen at its best validation checkpoint (epoch 28). Only a small region selector is trained. The existing baseline test result has already been reported; no test masks will be used to train or select the selector.

## Fixed first-experiment protocol

- Keep the original 445/64/128 training/validation/test scene splits.
- Downsample each full 1024 × 1024 image to 256 × 256 for one overview prediction. Upsample its change probability to the original grid.
- Divide the original scene into sixteen 256 × 256 regions. A zoom means processing a selected original-resolution region with the same BIT and replacing that part of the overview prediction.
- Use budgets 0, 1, 2, 4, 8, 16. Every selection strategy receives the same overview and the same number of zooms. The original full-resolution reference uses sixteen tiles without the overview.
- Train the selector on training scenes only. Its inputs are the two downsampled RGB images, overview probability, and overview entropy. No full-resolution ground truth, fine predictions, or scene IDs are selector inputs.
- Supervision measures the actual reduction in segmentation errors when a region is processed at full resolution. False-negative and false-positive costs are derived from aggregate **training-only** coarse F1, using the first-order F1 improvement: `(2 - r) * delta_TP - r * delta_FP`, where `r` is training coarse F1. This is a surrogate for global F1 improvement, not the exact nonlinear gain of a sequence of zooms.
- Select the selector checkpoint by mean validation F1 at budgets 2, 4, 8. Use a fixed 80-epoch initial training budget.
- Compare learned selection with uncertainty (mean entropy), change probability, spatially distributed fixed selection, and random selection (ten fixed random seeds). Report a ground-truth utility ordering separately as a hindsight diagnostic, never as deployable performance.
- Freeze the selected router before evaluating the test split. Report negative results if learned selection does not outperform simpler methods.

Additional size analysis uses 8-connected foreground regions from the binary masks (not true building-instance annotations). Areas are grouped as small (1–256 original-resolution pixels), medium (257–1,024), and large (>1,024). A region is considered recovered when at least 50% of its ground-truth pixels are predicted changed. This coverage recall must be read alongside pixel F1/false positives; it is not instance detection mAP.

## What this first version establishes

It tests whether a learned one-shot ranking can allocate a fixed zoom budget effectively. It does not yet implement a sequential policy that observes each zoom result before choosing another region, nor a learned stopping policy.

All-region fine predictions may be cached offline to evaluate many selection strategies without repeating BIT inference. That cache is evaluation infrastructure: the deployed inference path must compute only selected regions. Actual live timings must use that path, include overview and routing overhead, and be distinguished from theoretical model-input counts.

The overview uses a frozen detector trained on 256-pixel crops at the native resolution. Applying it to a downsampled full scene introduces a scale change. Its coarse accuracy is therefore a result to measure, not an assumption. If it is too weak, a separately trained overview model is a possible later experiment, with a new documented protocol.

## Planned outputs

Training history, frozen selector, validation/test budget curves, live runtime measurements, representative zoom visualizations, and a report explaining whether there is a useful accuracy–computation trade-off. Region ranking does not itself establish publication-level novelty.
