# Probability-based zoom stopping

The user requested retraining the selector so it can continue inspecting up to 16 regions and stop according to a probability threshold. The selected preference is accuracy over speed.

## Model and state

The original BIT detector remains frozen. A new router starts from the trained 8-channel router's feature weights, with two extra input channels: the current probability map and a visited-region map. After every zoom, the native-resolution prediction updates both the output mask and a downsampled probability feedback map. The router then scores remaining regions again. A tile is never revisited.

The router outputs a logit estimating the probability that inspecting a region provides useful benefit, plus an auxiliary utility estimate. Usefulness means the original training-only weighted improvement utility exceeds 0.01 utility units (approximately 6.6 weighted pixel-error units per tile). This is not the probability of building change and not a guarantee that the entire mask is accurate. Region outcomes are independent for hard tile replacement; feedback can improve prediction of unvisited outcomes but does not change their actual cached utility target.

## Supervision and selection

- Keep all original train/validation/test scene splits.
- Train on 445 scenes, including random visited states constructed from **predicted** fine probability maps, not ground-truth feedback.
- Use unweighted binary cross-entropy on unvisited regions plus 0.2 times Huber loss on standardized utility. Shared rotations/flips transform image state and region labels together.
- Train 80 router epochs; choose the checkpoint by validation BCE over fixed visited counts 0/4/8/12 on the 64 validation scenes.
- With that checkpoint frozen, simulate a full 16-step trajectory per validation scene. Thresholds stop at the first step where the maximum remaining usefulness probability is below the threshold. Rank the next action by that probability.
- Select the threshold giving the fewest mean zooms while aggregate validation F1 is at least full-resolution validation F1 minus 0.005 (0.5 percentage points). Break ties by higher F1. A threshold of zero permits all sixteen regions, ensuring an available full-resolution endpoint. The validation target does not guarantee the same F1 gap on test data.
- Freeze checkpoint and threshold before evaluation on the 128 test scenes. Preserve previous fixed-budget experiment outputs.

## Live behavior

At each step: compute probabilities for unvisited tiles; stop if none meet the frozen threshold; otherwise inspect the highest-probability tile, update feedback, and repeat. The hard cap is 16 zooms. The test/ground-truth mask is never an input. Returning early may miss real changes. Sequential batch-1 inference can be slower than the original batched full-resolution baseline even when fewer regions are visited; benchmark actual execution rather than infer speed from tile counts.

Offline caches hold frozen-detector fine probability feedback to simulate states efficiently. They are evaluation/training infrastructure. Live inference computes only the tiles it actually visits.
