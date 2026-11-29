# One-pass probability selection with batched fine processing

The user requested processing selected regions together rather than rerunning the selector after every fine prediction. Reuse the trained stopping selector at its initial, unvisited state. It scores all sixteen regions once. Select every region whose predicted usefulness probability meets a threshold, up to sixteen, and execute exactly one native-resolution detector batch for those regions. If none qualify, run no fine batch. The original detector and trained selector weights are unchanged.

Recalibrate probability temperature and threshold on the 64 validation scenes because one-pass inference has different state distributions from sequential inference. Use the same accuracy preference: minimize mean selected regions while validation F1 is within 0.5 percentage points of the full-resolution reference. Freeze the policy before test execution. No test labels are used to set the threshold.

Time real execution on all 128 original test scenes, after warm-up, with rotated method order and synchronized CUDA. Compare against both the previous sequential policy and an equally optimized full-resolution reference that processes all sixteen regions in one batch. The selector runs once; all selected crops are processed together with a maximum fine batch size of sixteen. Timing includes preprocessing, routing and mask assembly, but excludes archive reads and evaluation scoring.

This changes scheduling and threshold calibration, not model training. It gives up intermediate feedback for efficient batching. Selecting all sixteen also incurs overview/routing overhead, unlike the direct full-resolution reference. Fewer selected regions do not guarantee lower latency; report actual timings and test accuracy.
