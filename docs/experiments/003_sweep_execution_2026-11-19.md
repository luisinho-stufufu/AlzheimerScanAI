# W&B Sweep execution report — 2026-11-19

## Status

The existing W&B sweep `1nv9pl1w` was resumed after explicit user
authorization and successful local data, environment, GPU, and test checks.
The agent was started at 2026-11-19 21:55 (local system time) with a limit of
21 additional runs. The first block completed 16 remote runs and is no longer
active. A new agent was started on 2026-11-20 for five additional runs.
The first run of the new block is `h9qc4d3l` (`wise-sweep-17`).

## 2026-11-20 resumed block

The five-run reactivation completed. Final peak mean-fold CV ROC-AUC values
were:

| Run | Peak CV ROC-AUC | Duration |
|---|---:|---:|
| `h9qc4d3l` | 0.75350 | 1430.7 s |
| `wd8ug0o2` | 0.73076 | 1386.8 s |
| `o5sp9l4x` | 0.72057 | 1342.7 s |
| `a2hf43fy` | 0.73498 | 1408.7 s |
| `0u1ey9y2` | 0.76323 | 1413.9 s |

No resumed run exceeded the existing 0.7791 prior reference or the overall
sweep leader `curious-sweep-3` at 0.76847. The sweep remote state is
RUNNING with 21 registered runs after this block. The top configuration is
being repeated with `model_seed=43` and the same subject-grouped folds.

The `model_seed=43` replica completed with peak mean-fold CV ROC-AUC
`0.74536`, final-epoch mean-fold AUC `0.72513`, duration `1419.1 s`, and
peak allocated GPU memory `2.48 GB`. This is below the seed-42 leader result
of `0.76847`, so the configuration is not yet considered stable or final.

The first resumed run is W&B run `rnz6ad9x`, with parameters:

- ResNet18, `zscore_clip`, light augmentation, 64³ input.
- Three subject-grouped folds, 12 maximum epochs, Train partition only.
- Adam, learning rate `1.82946e-4`, batch size 1, dropout 0.1,
  weight decay 0.01.
- Run URL:
  `https://forge.coreweave.com/wandb/luiservi-universitat-jaume-i/AlzheimerScanAI/runs/rnz6ad9x`

W&B's agent reported the run as active and synchronized. It warned that the
project argument is ignored for sweep runs; the run is associated with the
existing project and sweep as expected. No sweep was created and no remote
credentials were printed or stored in this report.

Run `rnz6ad9x` completed all 12 epochs successfully:

| Peak mean-fold CV ROC-AUC | Peak epoch | Final-epoch CV ROC-AUC | Duration | Peak allocated GPU memory |
|---:|---:|---:|---:|---:|
| 0.67556 | 2 | 0.59861 | 1430.9 s (23.85 min) | 2.48 GB |

Its epoch-wise mean-fold AUC varied substantially: 0.5339, 0.6756, 0.5160,
0.3701, 0.5624, 0.4027, 0.5467, 0.6298, 0.4349, 0.5205, 0.4016, 0.5986.
This is below the prior 0.7791 Train-CV reference and is only one search
trial, not evidence that the broader search is unhelpful.

The local run artifact is
`outputs/cross_validation/vibrant-sweep-4_rnz6ad9x/`. W&B marked the run
finished and then immediately assigned the next run. A `shutdown can only be
called once` line appeared in the agent output during run cleanup, but the run
uploaded its summary and the agent successfully continued; this is being
monitored as a non-fatal SDK warning.

Run `km0k4wcy` (`playful-sweep-5`) also completed all 12 epochs:

| Peak mean-fold CV ROC-AUC | Peak epoch | Final-epoch CV ROC-AUC | Duration | Peak allocated GPU memory |
|---:|---:|---:|---:|---:|
| 0.72371 | 9 | 0.68845 | 1418.6 s (23.64 min) | 2.48 GB |

Configuration: AdamW, learning rate `1.93022e-4`, batch size 1, dropout 0.3,
weight decay 0.001. The peak is below the prior 0.7791 reference. Its local
artifact is `outputs/cross_validation/playful-sweep-5_km0k4wcy/`.

The sixth overall trial, `jc36bwuc` (`atomic-sweep-6`), is active with Adam,
learning rate `5.24361e-5`, batch size 1, dropout 0.3, and weight decay 0.01.
At the latest check, five runs were finished in the sweep and this sixth run
was active. The original agent request still has further runs pending.

## Preflight checks

- Read `PROJECT_CONTEXT.md`, the shared status, the Sweep YAML, and the resume
  runbook. The setup remains ResNet18, Train-only `zscore_clip` and light
  augmentation, Bayesian search over optimizer, learning rate, batch size,
  dropout, and weight decay, with Hyperband, 3 folds, 12 epochs, and 64³ input.
- The existing Sweep was queried read-only before launch. It was accessible,
  remotely marked `RUNNING`, and had three finished runs, with no local
  training or agent process. W&B CLI authentication worked.
- The external data volume had initially been unavailable. It was mounted at
  `/run/media/luisinho/Datos`; all manifests then resolved to source MRI and
  matching brain masks.
- Full data audit: 226/226 subjects checked, zero errors; all canonical
  volumes are RAS, 256 x 256 x 256, 1 mm isotropic. Partitions: Train 158,
  Validation 34, Test 34. No model selection used Validation or Test.
- A new stratified visual mask-QC montage sampled one subject per class in
  each split (six subjects, three planes each): `outputs/data_qc/expanded_mask_visual_check.png`.
  No gross mask-coverage or alignment issue was apparent in this spot-check.
  This is not a full manual anatomical review.
- `tests/test_data_pipeline.py`: 16 passed. Missing `pytest` was installed in
  the virtual environment only; project dependency manifests were not changed.
- CV and training CLI help checks passed; the Sweep YAML parsed and matched the
  expected entry point and fixed experiment settings.
- GPU: NVIDIA GeForce RTX 5070 Laptop GPU, 8151 MiB visible; 7798 MiB free
  before launch. No existing compute process was active.
- Repository already contained numerous unrelated staged/unstaged/untracked
  project files before this execution; they were preserved.

## Execution and monitoring plan

The agent command is:

```bash
.venv/bin/wandb agent --count 21 luiservi-universitat-jaume-i/AlzheimerScanAI/1nv9pl1w
```

The command requests up to 21 further runs on the existing Sweep. Hyperband
may stop individual runs early; failed, pruned, and fully completed runs must
be reported separately. The earlier full-trial timing was about 24 minutes;
21 full runs could take roughly 8–9 hours, but actual time depends on pruning,
hardware load, and failures.

After the agent finishes:

1. Re-query W&B and summarize run states, configurations, peak and final
   `cv_val_auc`, pruning/failures, wall time, and GPU memory.
2. Compare against the previous Train-CV reference (peak 0.7791) without
   treating maximum CV scores as unbiased generalization estimates.
3. Repeat shortlisted settings with a second seed, preserving grouped folds
   and avoiding official Test for selection.
4. Fit the selected configuration on all Train; use Validation for checkpoint
   and operating-threshold selection; freeze choices before one Test evaluation.
5. Update this report, `docs/PROJECT_STATUS.md`, `docs/changes/README.md`, and
   the main experiment log with actual results only.

The long-run process is still active as of this report. If interrupted, inspect
the latest remote run count/states before choosing a remaining `--count`; do
not assume all requested runs completed or start duplicate agents blindly.
