# Experiment 001: MRI intensity preprocessing comparison

## Objective and status

Compare the FreeSurfer `T1.mgz` baseline with train-fitted percentile clipping
and masked z-score, and an optional CLAHE contrast-enhancement variant, using
the same subject-level 3D model protocol. An initial real-MRI pilot, controlled masked-baseline versus z-score
comparison, augmentation comparison, and a small predeclared hyperparameter
probe have been run. All CV results remain exploratory. Full-Train fitting,
official Validation selection, and one-time held-out Test evaluation completed
on 2026-11-21; the final metrics and limitations are in
[`004_final_evaluation_2026-11-21.md`](004_final_evaluation_2026-11-21.md).

## Data Leakage Prevention

- The fixed manifests assign each participant to exactly one of Train (158),
  Validation (34), or Test (34). All sessions for a participant must remain in
  the same partition; the manifest loader validates the participant/session
  relationship and rejects cross-partition subject overlap.
- Training fits the P1/P99 intensity clipping limits and masked intensity
  mean/standard deviation using only Train records. A deterministic sample of
  at most 100,000 brain voxels per training subject estimates these parameters
  to avoid accumulating the full cohort in memory. Parameters and a fingerprint
  of the training subject IDs are saved locally and reused unchanged for
  Validation and Test.
- Every variant uses the same positive brain mask and zero background so
  normalization is the only intended difference. The baseline preserves
  original intensities inside the mask, without clipping or z-scoring. The
  z-score-with-clipping variant clips brain voxels with Train-fitted P1/P99
  bounds and standardizes them with Train-fitted global masked mean and standard
  deviation. No per-volume or future-split statistics are recalculated.
- CLAHE uses the Train-fitted clipping bounds and fixed kernel/clip-limit
  settings. Its local histogram operation is applied independently per input
  volume (no cohort-level fitting); it is experimental because it can alter
  tissue contrast and should be judged only from Validation.
- The W&B hyperparameter sweep uses three-fold stratified group cross-validation
  within Train. Each fold fits preprocessing parameters and its class weight
  using only that fold's training subjects. Official Validation and Test do not
  contribute to sweep scoring. After choosing hyperparameters, retrain on the
  complete Train partition and use official Validation for model/checkpoint
  selection; evaluate Test once after all decisions are frozen.

The training commands print a `Data Leakage Prevention` message and the fitted
training subject fingerprint to their logs. The full-Train preprocessing
parameters are stored in `outputs/training/preprocessing_<method>.json` (local,
excluded from Git). Each final training run saves its configuration, epoch
metrics (`metrics.jsonl`), and best Validation checkpoint in a unique
subdirectory under `outputs/training/`. Each sweep run saves grouped-CV
configuration, fold-specific preprocessing fingerprints, metrics, and model
states under `outputs/cross_validation/`.

## Fixed data and input protocol

- Task: CDR 0 versus CDR > 0; this is not a confirmed Alzheimer diagnosis.
- Train class counts: CDR 0 = 93 and CDR > 0 = 65; therefore
  `pos_weight = 93 / 65 ≈ 1.4308`, calculated from Train labels only.
- Source: one FreeSurfer `T1.mgz` and its aligned `brainmask.mgz` per subject.
- Canonical orientation: RAS. Source volumes are `256 x 256 x 256` at `1 mm`;
  the initial 8 GB GPU sweep uses trilinear resize to `64 x 64 x 64` and
  batch-size candidates 1 and 2. The source images are not overwritten.
- Model input: complete 3D volumes; axial/coronal/sagittal slices are QC views,
  not separate model inputs.
- Candidate models: MONAI 3D ResNet18 and DenseNet121; one binary logit.
- Loss: `BCEWithLogitsLoss` with positive-class weight
  `n_train(CDR=0) / n_train(CDR>0)`, calculated from Train only.
- The prepared broad W&B sweep fixes ResNet18, `zscore_clip`, and light
  augmentation, then searches Adam/AdamW, learning rate `5e-5` to
  `3e-4`, batch size 1 or 2, dropout 0.1/0.2/0.3, and weight decay
  0.001/0.01/0.03. Three-fold grouped CV runs at input size 64 for 12 epochs,
  with Hyperband and a recommended cap of 24 trials. Use the same fixed fold,
  model and augmentation seeds during the sweep; repeat only shortlisted
  settings with a second model seed before selecting the final candidate.
  W&B's `cv_val_auc` summary is the best epoch's mean-fold AUC, not the last
  epoch's value. The
  conservative resolution and batch sizes reflect the RTX 5070 Laptop's 8 GB
  VRAM; raise them only after measuring peak memory.
- W&B logs each epoch's `cv_train_loss`, `cv_val_loss`, `cv_val_accuracy`,
  `cv_val_f1`, `cv_val_precision`, `cv_val_recall`, and `cv_val_auc` across
  folds. The sweep selects by peak mean-fold ROC-AUC; because this selects
  across epochs and trials on the same small Train folds, it is a search
  statistic, not an unbiased performance estimate. No official Validation or
  Test metrics enter the sweep. Each CV artifact also records elapsed
  wall-clock seconds and peak allocated GPU memory (when CUDA is used), and
  exposes them in the W&B run summary.
- The local environment uses PyTorch `2.11.0+cu128` on an NVIDIA RTX 5070
  Laptop GPU (7.57 GiB visible memory). Synthetic batch-1 forward/backward
  steps at 64³ passed for both architectures, with peak allocated memory of
  0.69 GiB (ResNet18) and 0.27 GiB (DenseNet121). This validates the software
  path only; full CV experiments with real MRI volumes have since completed.
- A Train-only mask/background audit over all 158 MRI volumes found nonzero
  intensities outside the brain mask in all 158. The mean masked brain fraction
  was 8.74%; the mean fraction of outside-mask voxels with nonzero intensity
  was 18.21%. The audit is saved locally at
  `outputs/data_qc/train_mask_background_audit.json`. This justified changing
  the baseline to preserve only in-mask intensities with background zero.

## Preprocessing variants

| ID | Variant | Operation |
|---|---|---|
| A | `baseline` | Original FreeSurfer intensities inside the brain mask; no added clipping or normalization; background zero. |
| B | `zscore_clip` | Train-fitted P1/P99 clip bounds, applied within brain mask, then Train-fitted global masked mean/std z-score; outside-mask voxels set to zero. |
| C | `clahe` | Train-fitted P1/P99 bounds, followed by 3D CLAHE using fixed kernel size 32 and clip limit 0.01; background remains zero. Experimental only. |

The sample-based fitting procedure uses a fixed seed and equal maximum voxel
sample per subject. It is reproducible, but it is an approximation to exact
cohort-wide percentiles and statistics; the method and sample count are saved
with the preprocessing config.

Initial Train-only parameter fit, generated with seed 42 and up to 100,000
masked voxels per subject:

- Subjects used: 158 (Train only).
- Clipping P1/P99: 13.0 / 112.0 FreeSurfer intensity units.
- Clipped masked mean / standard deviation: 68.034401 / 29.881924.
- Local artifact: `outputs/training/preprocessing_zscore_clip.json`.

These are preprocessing parameters, not model metrics or evidence that the
transform improves classification.

## Initial real-MRI pilot (superseded protocol)

The first real-MRI pilot used the fixed Train partition only, with three-fold
`StratifiedGroupKFold`; each subject appeared in either the training or
validation side of a fold, never both. Official Validation and Test were not
used. This was a 3-epoch pipeline pilot, not a full model-selection experiment.
At that time baseline inadvertently retained signal outside the brain mask.
The implementation has since been corrected so every preprocessing variant
uses the same mask. Therefore these initial values are retained for
reproducibility but are **not comparable** with the controlled masked runs
below and must not be used to select a variant.

| Setting | Value |
|---|---|
| Model / preprocessing | MONAI ResNet18 / `baseline` |
| Input / batch size | `64³` / 1 |
| Optimizer / learning rate / dropout | AdamW / `1e-4` / 0.2 |
| CV | 3 subject-grouped folds; seed 42 |
| Training | 3 epochs; Train-only `pos_weight` in each fold |
| Mean-fold ROC-AUC (epoch 1 / 2 / 3) | 0.5674 / 0.5173 / 0.4595 |
| Mean-fold F1 (epoch 1 / 2 / 3) | 0.5829 / 0.0000 / 0.3872 |
| Mean-fold accuracy (epoch 1 / 2 / 3) | 0.4113 / 0.5887 / 0.5120 |
| Mean-fold precision / recall / specificity (epoch 1) | 0.4113 / 1.0000 / 0.0000 |

The sharp variation in threshold-dependent metrics across only three epochs
shows that this is not a converged or reliable model estimate. The highest
observed mean-fold ROC-AUC was at epoch 1 (0.5674), but this short pilot does
not establish a useful classifier or justify choosing a preprocessing variant.
Do not compare these values with official Validation/Test performance or
interpret them as clinical evidence.

![Initial unmasked pilot grouped-CV curves](figures/001_baseline_pilot_curves.png)

Machine-readable per-epoch metrics and run configuration are in
`outputs/cross_validation/ResNet18_baseline_20261018T091418016566Z/`; the
captured console log is `outputs/cross_validation/pilot_console.log`. These
runtime artifacts are local and excluded from Git; the table and plot above
preserve the summary in this tracked report.

### Class imbalance and augmentation decision

Train contains 93 CDR-0 and 65 CDR-greater-than-zero subjects (ratio 1.43:1),
which is a moderate imbalance already addressed by a fold-specific
`pos_weight` in `BCEWithLogitsLoss`. Do not duplicate subjects or synthetically
balance the validation folds. The first pilot intentionally uses no
augmentation so it establishes a clean baseline. If augmentation is tested,
apply plausible 3D transforms dynamically to training samples only, independently
inside each CV fold; keep validation samples unchanged and report it as a
separate experiment. Augmentation is not a substitute for subject-level
splitting or class-aware metrics.

## Commands

```bash
.venv/bin/python -m src.data.audit_3d_dataset
.venv/bin/python -m src.models.cross_validation --preprocessing baseline --model ResNet18 --input-size 64 --batch-size 1 --epochs 12
.venv/bin/python -m src.models.cross_validation --preprocessing zscore_clip --model ResNet18 --input-size 64 --batch-size 1 --epochs 12
.venv/bin/python -m src.models.cross_validation --preprocessing clahe --model ResNet18 --input-size 64 --batch-size 1 --epochs 12

# Once hyperparameters are chosen, retrain with augmentation on Train only
# and use official Validation to select a checkpoint:
.venv/bin/python -m src.models.train --preprocessing zscore_clip --model ResNet18 --augmentation light --augmentation-seed 10042 --input-size 64 --batch-size 1 --epochs 30

# After freezing choices, evaluate the selected checkpoint:
.venv/bin/python -m src.models.evaluate --checkpoint outputs/training/<run>/best_model.pt --split validation
.venv/bin/python -m src.models.evaluate --checkpoint outputs/training/<run>/best_model.pt --split test

# W&B sweep
.venv/bin/wandb sweep config/wandb_sweep.yaml
.venv/bin/wandb agent --count 24 <sweep-id>
```

Do not rerun or select variants based on Test results. W&B authentication is
optional for local training and required only when enabling sweep/logging. A
single short real-MRI sweep trial should be used to measure end-to-end duration
and peak GPU memory before committing to all 24 trials.

## Required evaluation report

For each final Validation and Test report, record the complete confusion matrix
(TP, TN, FP, FN), accuracy, precision, recall/sensitivity, specificity, F1, and
ROC-AUC. Reports are written to `outputs/evaluation/` as JSON. Include the
checkpoint, preprocessing configuration/fingerprint, input size, seed, selected
hyperparameters, and limitations in the experiment results.

## Controlled masked preprocessing comparison

Both runs used the fixed Train partition only and the same three
`StratifiedGroupKFold` partitions, seed, model, optimizer, learning rate,
dropout, input resolution, and batch size. The only intended difference was
preprocessing. Official Validation and Test were not used.

| Setting | Masked baseline | Masked z-score + clipping |
|---|---:|---:|
| Model | MONAI ResNet18 | MONAI ResNet18 |
| Input / batch | `64³` / 1 | `64³` / 1 |
| Optimizer / LR / dropout | AdamW / `1e-4` / 0.2 | AdamW / `1e-4` / 0.2 |
| Folds / seed / epochs | 3 / 42 / 8 | 3 / 42 / 8 |
| Best observed mean fold ROC-AUC (epoch) | 0.5642 (6) | 0.6817 (8) |
| Fold ROC-AUC at that epoch (1 / 2 / 3) | 0.5249 / 0.5748 / 0.5929 | 0.7713 / 0.5733 / 0.7005 |
| Across-fold ROC-AUC SD at that epoch | 0.0352 | 0.1003 |
| Mean fold F1 at that epoch | 0.4350 | 0.4607 |
| Mean fold accuracy at that epoch | 0.4554 | 0.6646 |
| Mean fold validation BCE at that epoch | 0.8319 | 0.7746 |

At the same epoch (8), the metrics were:

| Metric at epoch 8 | Masked baseline | Masked z-score + clipping |
|---|---:|---:|
| Mean fold ROC-AUC | 0.5630 | 0.6817 |
| Mean fold F1 | 0.1956 | 0.4607 |
| Mean fold accuracy | 0.5321 | 0.6646 |
| Mean fold precision | 0.1384 | 0.7000 |
| Mean fold recall / sensitivity | 0.3333 | 0.3557 |
| Mean fold specificity | 0.6667 | 0.8817 |
| Mean fold validation BCE | 0.8508 | 0.7746 |

Across the eight epochs, mean-fold
ROC-AUC varied between 0.3878–0.5642 (baseline) and 0.4428–0.6817 (z-score).
The best observed AUC is selected from these same CV curves, so it is an
exploratory selection statistic, not an unbiased final estimate. Fold 2 was
nearly unchanged at each setting's best epoch (0.5748 vs 0.5733), while folds
1 and 3 were higher for z-score; the variability and one-seed design call for
caution.

The z-score training loss continued to decrease through epoch 8, while the
best mean ROC-AUC also occurred at epoch 8. This suggests the run may not have
reached a stable plateau. F1 also varied substantially by epoch and threshold,
so do not conclude that the current checkpoint is ready for final evaluation.
These results support carrying `zscore_clip` forward as the leading candidate
for further CV, but do not prove it is generally superior.

![Controlled masked preprocessing comparison](figures/001_masked_preprocessing_comparison.png)

Exact fold-by-epoch metrics, checkpoints, and configurations are stored
locally:

- Masked baseline:
  `outputs/cross_validation/ResNet18_baseline_20261018T094953121381Z/`
- Masked z-score + clipping:
  `outputs/cross_validation/ResNet18_zscore_clip_20261018T100542804754Z/`
- Train mask audit:
  `outputs/data_qc/train_mask_background_audit.json`

### Interpretation and next experiments

The first unmasked pilot is superseded and not used in the comparison. With the
controlled mask, z-score + clipping is promising, but the 8-epoch evidence was
not enough to establish stability. A 12-epoch comparison, a second z-score
seed, and controlled regularization probes have now completed; findings are
summarized below. Keep CLAHE and augmentation as separate later experiments;
neither official Validation nor Test may be used during these Train-only CV
comparisons.

The CLAHE comparison and exploratory W&B hyperparameter search have been run.
The final checkpoint and operating threshold were selected on Validation, and
the held-out Test was evaluated once. See
[`004_final_evaluation_2026-11-21.md`](004_final_evaluation_2026-11-21.md);
the remote W&B Sweep state has not been rechecked since its last report.

## Extended comparison and second-seed replication

Three additional Train-only runs used ResNet18, 3-fold
`StratifiedGroupKFold`, `64³` input, batch size 1, AdamW (`1e-4`), dropout
0.2, and 12 epochs. Baseline and z-score at seed 42 used identical folds and
initialization seeds. The seed-43 z-score run changes both the model
initialization and the shuffled fold assignment; it is a reproducibility
replication, not an isolated random-initialization comparison. Official
Validation/Test were not used.

| Run | Epoch with best mean-fold ROC-AUC | Best mean-fold ROC-AUC | Fold AUCs at that epoch | Mean-fold F1 | Final-epoch ROC-AUC |
|---|---:|---:|---|---:|---:|
| Masked baseline, seed 42 | 8 | 0.5766 | 0.6232 / 0.5645 / 0.5422 | 0.1956 | 0.4432 |
| Masked z-score + clipping, seed 42 | 9 | 0.7548 | 0.7830 / 0.7302 / 0.7512 | 0.4548 | 0.7025 |
| Masked z-score + clipping, seed 43 | 10 | 0.7451 | 0.7449 / 0.7977 / 0.6928 | 0.6323 | 0.7146 |

At each run's best-AUC epoch, the remaining threshold-0.5 metrics were:

| Run | Accuracy | Precision | Recall / sensitivity | Specificity | Mean fold validation BCE |
|---|---:|---:|---:|---:|---:|
| Masked baseline, seed 42 | 0.5321 | 0.1384 | 0.3333 | 0.6667 | 0.8509 |
| Masked z-score + clipping, seed 42 | 0.6771 | 0.7863 | 0.3658 | 0.8925 | 0.7585 |
| Masked z-score + clipping, seed 43 | 0.6207 | 0.5609 | 0.7843 | 0.5054 | 0.8025 |

At the common final epoch 12, mean-fold ROC-AUC for z-score was 0.7025 and
0.7146 across the two runs, while baseline was 0.4432. This supports
`zscore_clip` as the leading preprocessing candidate within this dataset and
protocol. Its ROC-AUC at the individually selected peak was also similar
across the two runs (0.7548 and 0.7451), and all three folds exceeded 0.69 at
those selected epochs. These are promising internal-CV results, not final
generalization estimates: the folds are small, the best epochs were selected
from the same curves, and seed 43 changes the fold membership as well as model
initialization.

The explicit `--fold-seed` preserves subject partitions, while
`--model-seed` independently changes model initialization and model-side
stochasticity. The training sampler has its own fold-seeded generator, keeping
minibatch ordering fixed across a paired run. This isolates initialization
more cleanly than the earlier seed-43 run.

The z-score runs show a clear train/validation gap: training BCE fell to
0.0805 and 0.1420 by epoch 12, while validation BCE was 0.8003 and 0.8687.
Their ROC-AUC peaks occurred at epochs 9 and 10 and then declined by epoch 12.
The baseline did not show the same train-loss decrease and its ROC-AUC fell to
0.4432 at epoch 12. This is consistent with overfitting in the z-score runs
and an unstable/weak baseline under these settings. Threshold-dependent recall
also varied materially by seed (0.3658 vs 0.7843 at each run's best-AUC epoch);
do not infer an operating threshold or sensitivity guarantee from these
results.

![Extended masked preprocessing comparison](figures/001_extended_masked_comparison.png)

Run artifacts are retained locally, with every fold-by-epoch metric and
checkpoint:

- Masked baseline, seed 42:
  `outputs/cross_validation/ResNet18_baseline_20261018T105835019847Z/`
- Masked z-score + clipping, seed 42:
  `outputs/cross_validation/ResNet18_zscore_clip_20261018T112143163326Z/`
- Masked z-score + clipping, seed 43:
  `outputs/cross_validation/ResNet18_zscore_clip_20261018T114509146245Z/`

### Controlled regularization probes

Here, CV train/validation loss is the mean per-subject weighted binary
cross-entropy (`BCEWithLogitsLoss` with each fold's training-only
`pos_weight`). Lower loss indicates better probabilistic fit under this
specific loss, but there is no universal cutoff for a "good" value. Only
compare absolute values when task, folds, weights, and model setup match.
Read training and validation curves together with AUC and threshold-dependent
metrics: a falling training loss alongside a rising validation loss signals
overfitting rather than progress.

Four runs used the same `zscore_clip` data, ResNet18, seed-42 three-fold
subject-grouped CV, `64³` inputs, batch size 1, 12 epochs, and AdamW. This
preserves the same fold assignment and initialization seeds. The reference
configuration is dropout 0.2, LR `1e-4`, and AdamW's default weight decay
`0.01`. Follow-up runs changed one factor at a time: dropout 0.5; LR `3e-5`;
and finally dropout 0.5 plus weight decay `0.05`. Each fold computes its own
training-only preprocessing and class weight. Official Validation and Test
were not used.

| Setting | Best-AUC epoch | Mean fold ROC-AUC | Fold AUCs | Mean fold F1 | Train / validation BCE at best-AUC epoch | Final-epoch ROC-AUC |
|---|---:|---:|---|---:|---|---:|
| Dropout 0.2, LR `1e-4`, WD `0.01` (reference) | 9 | 0.7548 | 0.7830 / 0.7302 / 0.7512 | 0.4548 | 0.3773 / 0.7585 | 0.7025 |
| Dropout 0.5, LR `1e-4`, WD `0.01` | 10 | 0.7024 | 0.6554 / 0.7698 / 0.6820 | 0.5762 | 0.5480 / 0.7631 | 0.6890 |
| Dropout 0.2, LR `3e-5`, WD `0.01` | 12 | 0.6734 | 0.7287 / 0.6862 / 0.6052 | 0.2947 | 0.0212 / 0.9001 | 0.6734 |
| Dropout 0.5, LR `1e-4`, WD `0.05` | 8 | 0.6706 | 0.7581 / 0.5748 / 0.6790 | 0.4422 | 0.7279 / 0.7913 | 0.5944 |

The dropout-0.5 run kept validation BCE near the reference at its best-AUC
epoch and raised training BCE, narrowing the loss gap, but its best mean AUC
fell from 0.7548 to 0.7024. A higher weight decay (0.05) narrowed the gap
further at its selected epoch but reduced peak AUC to 0.6706 and declined to
0.5944 by epoch 12. The lower learning rate did not prevent overfitting:
training BCE fell to 0.0212 while validation BCE rose to 0.9001. These probes
do **not** demonstrate improved predictive performance; none surpassed the
reference setting, and threshold-0.5 F1 is variable.

The checkpoint selection metric is the highest mean fold ROC-AUC observed
across these same 12 epochs. Because this is an exploratory selection from
repeated measurements on small folds, the peak values are optimistic and are
not unbiased generalization estimates. Early stopping was not enabled; the
cross-validation runner already retains the best-scoring fold models, and
stopping sooner would primarily reduce compute rather than improve the
reported selection statistic.

![Controlled regularization probes](figures/001_regularization_probes.png)

Artifacts for all settings remain local under `outputs/cross_validation/`:

- Reference, dropout 0.2 / LR `1e-4` / WD `0.01`:
  `ResNet18_zscore_clip_20261018T112143163326Z/`
- Dropout 0.5 / LR `1e-4` / WD `0.01`:
  `ResNet18_zscore_clip_20261018T121044791634Z/`
- Dropout 0.2 / LR `3e-5` / WD `0.01`:
  `ResNet18_zscore_clip_20261018T123235030236Z/`
- Dropout 0.5 / LR `1e-4` / WD `0.05`:
  `ResNet18_zscore_clip_20261018T125725194696Z/`

### CLAHE comparison

The Train-only CLAHE probe used ResNet18, `64³` inputs, batch size 1, AdamW
(LR `1e-4`, weight decay `0.01`), dropout 0.2, 12 epochs, and the exact same
seed-42 grouped folds and model initialization seeds as the `zscore_clip`
reference. CLAHE clipping bounds were fitted independently on each fold's
training subjects; its kernel size (32) and clip limit (0.01) were fixed.
Official Validation and Test were not used.

| Preprocessing | Best-AUC epoch | Mean fold ROC-AUC | Fold AUCs | Mean fold F1 | Train / validation BCE at best-AUC epoch | Final-epoch ROC-AUC |
|---|---:|---:|---|---:|---|---:|
| `zscore_clip` (reference) | 9 | 0.7548 | 0.7830 / 0.7302 / 0.7512 | 0.4548 | 0.3773 / 0.7585 | 0.7025 |
| CLAHE | 8 | 0.5310 | 0.5337 / 0.5938 / 0.4654 | 0.1956 | 0.8469 / 0.8489 | 0.4715 |

Under this protocol, CLAHE did not improve discrimination over the reference;
its best mean AUC was close to chance and its final-epoch AUC fell to 0.4715.
Training and validation losses stayed similar and high, consistent with weak
learning rather than the pronounced train-loss collapse seen in the
z-score runs. The best-epoch selection is still based on these same folds and
epochs, so neither peak is an unbiased performance estimate. These results
do not establish that CLAHE is universally ineffective; only this fixed
3D-CLAHE configuration was tested.

![CLAHE and z-score grouped-CV comparison](figures/001_clahe_comparison.png)

The completed CLAHE artifacts are local at
`outputs/cross_validation/ResNet18_clahe_20261018T134250195006Z/`. CLAHE
transformation is now cached per sample in each in-memory Dataset after its
first access, avoiding recalculation across epochs without changing the
transformed tensors. The cache uses additional host memory and is discarded
when the run ends.

### Brain-mask visual quality control

A visual sample of four Train subjects (two per CDR class) was reviewed in
axial, coronal, and sagittal planes. No gross mask-coverage or alignment defect
was apparent in these examples. This is a limited spot-check, not a complete
manual review of all subjects or an anatomical validation. The local montage
is `outputs/data_qc/train_brain_mask_visual_check.png`; it is not used to
select model settings.

### Fixed-fold initialization replication

To separate initialization effects from fold assignment, two `zscore_clip`
runs used `fold_seed=42` and `training_shuffle_seed=42`, with model seeds 42
and 43. Both used ResNet18, AdamW (`1e-4`, weight decay `0.01`), dropout 0.2,
`64³`, batch size 1, and 12 epochs. The fold-specific training-subject
fingerprints are identical. This is a paired initialization comparison using
only Train; official Validation/Test were not used.

| Model seed | Best-AUC epoch | Mean fold ROC-AUC | Fold AUCs at best epoch | Mean fold F1 | Train / validation BCE at best-AUC epoch | Epoch-12 ROC-AUC |
|---:|---:|---:|---|---:|---|---:|
| 42 | 6 | 0.7391 | 0.7258 / 0.8094 / 0.6820 | 0.5196 | 0.5717 / 0.7655 | 0.6520 |
| 43 | 4 | 0.7161 | 0.7625 / 0.7654 / 0.6206 | 0.5934 | 0.7863 / 0.8056 | 0.7030 |

The best observed AUCs are close (difference 0.023), and at the common epoch 6
the AUCs are 0.7391 and 0.7143. The best epoch differs, and threshold-0.5
metrics also differ; by epoch 12, seed 43 is ahead. This suggests the broad
discrimination signal is not unique to one initialization, but the curves
remain noisy and both runs have a large Train/validation loss gap by the end
(0.0883/0.8733 and 0.1425/0.7972). Two initializations and three folds are
insufficient to claim stable performance or reliable generalization.

The peak AUCs are selected from the same 12-epoch CV curves, so they are
optimistic exploratory summaries. The lower validation BCE epoch differed
(epoch 6 for seed 42 and epoch 11 for seed 43), reinforcing that no checkpoint
or operating threshold should be selected from these CV peaks for final
reporting.

![Fixed-fold initialization replication](figures/001_fixed_fold_initialization_replication.png)

Run artifacts:

- `outputs/cross_validation/ResNet18_zscore_clip_20261018T143306393981Z/`
  (`fold_seed=42`, `model_seed=42`)
- `outputs/cross_validation/ResNet18_zscore_clip_20261018T140808264586Z/`
  (`fold_seed=42`, `model_seed=43`)

### Controlled 3D augmentation comparison

The comparison held fixed `zscore_clip`, ResNet18, fold seed 42, training
minibatch order, `64³` input, batch size 1, AdamW (`1e-4`, weight decay
`0.01`), dropout 0.2, and 12 epochs. It compares no augmentation against a
conservative 3D suite applied dynamically to fold-Train only: rotations up to
±5°, isotropic scale 0.95–1.05, normalized translations up to ±0.04,
intensity gain 0.9–1.1, additive bias ±0.05, and Gaussian noise with standard
deviation 0.03 in normalized intensity units. The volume and brain mask
receive the same affine transform; nearest-neighbor mask sampling keeps
background zero. Validation fold data remain unchanged. No flips or elastic
deformations are used. Augmentation RNG is separate from model and sampler
RNG and logged per fold.

| Model seed | Augmentation | Best-AUC epoch | Best mean-fold ROC-AUC | Fold AUCs | Mean-fold F1 | Train / validation BCE at best AUC | Epoch-12 AUC |
|---:|---|---:|---:|---|---:|---|---:|
| 42 | None | 6 | 0.7291 | 0.7669 / 0.7522 / 0.6682 | 0.5236 | 0.6043 / 0.7573 | 0.6890 |
| 42 | Light | 10 | 0.7679 | 0.7595 / 0.7991 / 0.7450 | 0.6807 | 0.6944 / 0.6964 | 0.7249 |
| 43 | None | 4 | 0.7161 | 0.7625 / 0.7654 / 0.6206 | 0.5934 | 0.7863 / 0.8056 | 0.7030 |
| 43 | Light | 6 | 0.7766 | 0.7639 / 0.7962 / 0.7696 | 0.5088 | 0.7443 / 0.7466 | 0.7427 |

For each model initialization, light augmentation increased the best observed
mean fold AUC (+0.0388 at seed 42; +0.0604 at seed 43), and it also increased
the common epoch-12 AUC (+0.0359 and +0.0397). The best-epoch AUC exceeded
0.74 on every fold in both augmented runs. At the selected epoch, validation
BCE was also lower with augmentation in both pairs. This is a consistent
promising signal across these two initializations, and train loss did not
collapse as far as in the unaugmented reference.

However, the model seeds are only two replications on the same 158 subjects
and fixed folds; all epochs and hyperparameters are repeatedly observed on
the same CV folds. Thus the selected peak AUC is optimistic, and this
comparison does not provide an independent generalization estimate. It also
does not create new independent subjects. A small, predeclared hyperparameter
comparison follows; official Validation/Test remain untouched.

![Paired light 3D augmentation comparison](figures/001_3d_augmentation_comparison.png)

Artifacts are local:

- No augmentation, model seed 42:
  `outputs/cross_validation/ResNet18_zscore_clip_20261018T151410643239Z/`
- Light augmentation, model seed 42:
  `outputs/cross_validation/ResNet18_zscore_clip_20261018T153700623433Z/`
- No augmentation, model seed 43:
  `outputs/cross_validation/ResNet18_zscore_clip_20261018T140808264586Z/`
- Light augmentation, model seed 43:
  `outputs/cross_validation/ResNet18_zscore_clip_20261018T160121283953Z/`

### Bounded augmentation hyperparameter probe

Three settings were compared on the same fixed, subject-grouped Train folds:
the light-augmentation reference (dropout 0.2, LR `1e-4`), dropout 0.3 at
the same learning rate, and LR `3e-4` with dropout 0.2. ResNet18, AdamW,
`64³` inputs, batch size 1, 12 epochs, weight decay `0.01`, and augmentation
strength were otherwise fixed. The reference and dropout-0.3 settings each
used model seeds 42 and 43; the higher-LR setting was run with seed 42 only.
Official Validation and Test were not used.

| Setting | Model seed | Peak epoch | Peak mean-fold ROC-AUC | Fold AUCs at peak | Train / validation BCE at peak | Epoch-12 ROC-AUC |
|---|---:|---:|---:|---|---|---:|
| Dropout 0.2, LR `1e-4` (reference) | 42 | 10 | 0.7679 | 0.7595 / 0.7991 / 0.7450 | 0.6944 / 0.6964 | 0.7249 |
| Dropout 0.3, LR `1e-4` | 42 | 10 | 0.7798 | 0.8035 / 0.8123 / 0.7235 | 0.6664 / 0.7157 | 0.7506 |
| LR `3e-4`, dropout 0.2 | 42 | 8 | 0.7111 | 0.7287 / 0.7273 / 0.6774 | 0.8071 / 0.7875 | 0.6313 |
| Dropout 0.2, LR `1e-4` (reference) | 43 | 6 | 0.7766 | 0.7639 / 0.7962 / 0.7696 | 0.7443 / 0.7466 | 0.7427 |
| Dropout 0.3, LR `1e-4` | 43 | 9 | 0.7700 | 0.8328 / 0.8490 / 0.6283 | 0.6784 / 0.7951 | 0.7275 |

Dropout 0.3's mean peak AUC across the two initializations is 0.7749 versus
0.7723 for dropout 0.2, a negligible difference relative to the observed
variation; dropout 0.3 wins one seed and loses the other. Its epoch-12 result
also changes direction between seeds. There is no reproducible evidence to
prefer the more complex setting, so keep dropout 0.2 as the simpler reference.
LR `3e-4` was clearly worse in this single-seed probe and should not be carried
forward as a candidate. These comparisons are small and repeatedly inspect the
same folds, so peak values are optimistic, not independent performance
estimates or grounds to promise improved accuracy.

![Bounded augmentation hyperparameter probe](figures/001_augmentation_hyperparameter_probe.png)

Artifacts are local:

- Dropout 0.3, model seed 42:
  `outputs/cross_validation/ResNet18_zscore_clip_20261018T162533757769Z/`
- LR `3e-4`, model seed 42:
  `outputs/cross_validation/ResNet18_zscore_clip_20261018T164914822629Z/`
- Dropout 0.3, model seed 43:
  `outputs/cross_validation/ResNet18_zscore_clip_20261018T171327415462Z/`

### Sweep-readiness resource pilot

A short real-MRI run exercised the current candidate and added per-run elapsed
time and peak allocated GPU memory to the CV artifacts. It used the same
three-fold Train-only protocol, ResNet18, `zscore_clip`, light augmentation,
seed 42, input `64³`, batch size 1, AdamW (`1e-4`, weight decay `0.01`),
dropout 0.2, and three epochs. The best mean-fold AUC was 0.7468 at epoch 2;
epoch-3 AUC was 0.7078. Threshold-0.5 F1 changed from 0.3956 to 0.5829 and
fold-level decisions were unstable, so these first-three-epoch metrics are
only a software/resource check, not a model comparison or performance claim.

The run took **400.7 seconds** and reached **2.48 GB** peak allocated GPU
memory on the RTX 5070 Laptop. Its artifact is
`outputs/cross_validation/ResNet18_zscore_clip_20261019T002313664762Z/`.

A full-length local CV trial with the same ResNet18 candidate then ran for 12
epochs. Its peak mean-fold AUC was **0.7720 at epoch 9**, with final-epoch AUC
0.7107; duration was **1437.6 seconds (23.96 minutes)** and peak allocated GPU
memory **2.48 GB**. The peak is selected on the same folds and is exploratory,
not a generalization estimate. A linear extrapolation of this ResNet18 timing
to 24 unpruned 12-epoch trials is about **9.6 hours**. Actual Sweep duration
will vary by architecture, batch size and Hyperband pruning. This local run
checks the full CV path and resource logging, but not W&B authentication or
Hyperband itself; local W&B credentials are not configured in this environment.
The artifact is `outputs/cross_validation/ResNet18_zscore_clip_20261019T003112044543Z/`.

### Real-MRI architecture probe: ResNet18 vs DenseNet121

To answer whether DenseNet121 is worth considering, one controlled run used
each architecture with the same Train-only grouped folds (fold seed 42),
model seed 42, `zscore_clip`, light Train-only augmentation, AdamW, LR
`1e-4`, weight decay `0.01`, dropout 0.2, batch size 1, `64³` inputs and 12
epochs. No official Validation or Test data were used.

| Architecture | Model seed | Parameters | Peak epoch | Peak mean-fold ROC-AUC | Fold AUCs at peak | Mean-fold F1 | Train / validation BCE at peak | Final AUC | Duration | Peak allocated GPU memory |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|
| ResNet18 | 42 | 33.16M | 9 | 0.7720 | 0.7698 / 0.8534 / 0.6928 | 0.4494 | 0.7085 / 0.7291 | 0.7107 | 23.96 min | 2.48 GB |
| ResNet18 | 43 | 33.16M | 6 | 0.7766 | 0.7639 / 0.7962 / 0.7696 | 0.5088 | 0.7443 / 0.7466 | 0.7427 | Not recorded | Not recorded |
| DenseNet121 | 42 | 11.24M | 12 | 0.6268 | 0.5205 / 0.6701 / 0.6897 | 0.1961 | 0.8171 / 0.8302 | 0.6268 | 22.47 min | 0.88 GB |
| DenseNet121 | 43 | 11.24M | 10 | 0.5643 | 0.7038 / 0.2962 / 0.6928 | 0.5685 | 0.8301 / 0.8230 | 0.4718 | 23.28 min | 0.88 GB |

Across two model initializations on the same folds, ResNet18's peak AUCs were
0.7720 and 0.7766; DenseNet121's were 0.6268 and 0.5643. Under this fixed
training setup, DenseNet121 is not a competitive candidate, so the broad Sweep
now focuses on ResNet18 rather than spending trials on the weaker architecture.
This is not proof that DenseNet121 is universally inferior: it only tests one
hyperparameter setting and two initializations. In this MONAI implementation
DenseNet121 has fewer parameters than ResNet18 (11.24M vs 33.16M), contrary to
the claim that its lower score is due to having more parameters. Neither
gradient collapse nor unreliable normalization statistics were measured. Peak
AUCs are selected over the same folds and epochs and are not unbiased
performance estimates.

![ResNet18 and DenseNet121 grouped-CV architecture probe](figures/001_resnet_densenet_architecture_probe.png)

Artifacts:

- ResNet18:
  `outputs/cross_validation/ResNet18_zscore_clip_20261019T003112044543Z/`
- DenseNet121:
  `outputs/cross_validation/DenseNet121_zscore_clip_20261019T005524011690Z/`
- DenseNet121, second initialization:
  `outputs/cross_validation/DenseNet121_zscore_clip_20261019T011903845267Z/`
- ResNet18, second initialization:
  `outputs/cross_validation/ResNet18_zscore_clip_20261018T160121283953Z/`

### Cosine learning-rate schedule probe

Two 20-epoch Train-only CV runs compared the current ResNet18 reference with
cosine decay, using identical folds, model seed 42, `zscore_clip`, light
Train-only augmentation, AdamW, LR `1e-4`, dropout 0.2, batch size 1, and
`64³` inputs. The cosine schedule kept the initial LR through epoch 6, then
decayed to 1% of its initial value by epoch 20. No official Validation or Test
data were used.

| Schedule | Peak mean-fold ROC-AUC (epoch) | Mean-fold ROC-AUC at epoch 20 | Validation BCE at epoch 20 | Duration | Peak allocated GPU memory |
|---|---:|---:|---:|---:|---:|
| None | 0.7791 (19) | 0.7787 | 0.7093 | 2369.2 s | 2.48 GB |
| Cosine from epoch 6 | 0.7665 (14) | 0.7247 | 0.8063 | 2363.5 s | 2.48 GB |

In this matched seed-42 comparison, cosine decay did not stabilize or improve
the selected AUC; the unscheduled run performed better at its peak and at the
final epoch. This is limited evidence from one initialization, not proof that
cosine schedules are generally harmful. Keep the no-scheduler reference for
the next search rather than assuming the scheduler recommendation is beneficial.

![ResNet18 grouped-CV cosine scheduler probe](figures/002_cosine_scheduler_probe.png)

Artifacts:

- No scheduler:
  `outputs/cross_validation/ResNet18_zscore_clip_20261019T014629187082Z/`
- Cosine from epoch 6:
  `outputs/cross_validation/ResNet18_zscore_clip_20261019T022602720784Z/`
- Plot: `figures/002_cosine_scheduler_probe.png`

### Resolution and mixed-precision probe

A real-MRI 96³ pilot with CUDA mixed precision completed one epoch in 189.3 s
and measured 2.23 GB peak allocated memory. The follow-up ran 12 epochs with
the same Train-only folds and seed as the 64³ no-scheduler 20-epoch control.
The comparison changes both resolution and numerical precision, so it is a
candidate probe rather than a perfectly isolated resolution ablation.

| Input / precision | Epochs | Peak mean-fold ROC-AUC (epoch) | Mean-fold ROC-AUC at epoch 12 | Duration | Peak allocated GPU memory |
|---|---:|---:|---:|---:|---:|
| `64³`, FP32 | 12 of 20 | 0.7540 (6) | 0.7175 | 118.5 s/epoch (20-epoch run) | 2.48 GB |
| `96³`, mixed precision | 12 | 0.7224 (4) | 0.5646 | 1613.2 s total | 2.63 GB |

For this seed and fixed training setup, the 96³ mixed-precision run did not
improve the mean-fold AUC and had a worse epoch-12 score. It used about
2.45 GiB peak allocation (2.63 GB decimal), so memory fit comfortably on the
available GPU, but resource feasibility alone is not evidence of better
classification. Keep 64³ for the current search; a single seed does not rule
out higher resolution with other hyperparameters.

![ResNet18 64-cubed versus 96-cubed mixed-precision probe](figures/003_resolution_amp_probe.png)

Artifacts:

- 64³ FP32 control:
  `outputs/cross_validation/ResNet18_zscore_clip_20261019T014629187082Z/`
- 96³ mixed precision:
  `outputs/cross_validation/ResNet18_zscore_clip_20261019T030929988057Z/`
- One-epoch resource pilot:
  `outputs/cross_validation/ResNet18_zscore_clip_20261019T030556022542Z/`
- Plot: `figures/003_resolution_amp_probe.png`

### Bayesian W&B sweep screen

Three valid trials ran from sweep `1nv9pl1w` in project `AlzheimerScanAI`.
All used ResNet18, `zscore_clip`, light augmentation, fixed subject-grouped
folds, model seed 42, `64³`, FP32, and no scheduler; W&B varied optimizer,
learning rate, batch size, dropout, and weight decay. Official Validation and
Test were not used.

| W&B run | Optimizer | LR | Batch | Dropout | Weight decay | Peak AUC (epoch) | Final AUC | Duration | Peak allocated GPU memory |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [`6xwg5v0h`](https://forge.coreweave.com/wandb/luiservi-universitat-jaume-i/AlzheimerScanAI/runs/6xwg5v0h) | Adam | 2.274e-4 | 2 | 0.2 | 0.001 | 0.7428 (5) | 0.7226 | 1379.7 s | 2.64 GB |
| [`1yhgyaeo`](https://forge.coreweave.com/wandb/luiservi-universitat-jaume-i/AlzheimerScanAI/runs/1yhgyaeo) | Adam | 8.084e-5 | 2 | 0.3 | 0.01 | 0.7282 (1) | 0.7196 | 1431.3 s | 2.64 GB |
| [`7vfi9odc`](https://forge.coreweave.com/wandb/luiservi-universitat-jaume-i/AlzheimerScanAI/runs/7vfi9odc) | AdamW | 1.413e-4 | 1 | 0.2 | 0.001 | 0.7685 (6) | 0.7360 | 1451.3 s | 2.48 GB |

The best of this three-trial screen (0.7685) did not beat the fixed
12-epoch reference (0.7720) or the 20-epoch no-scheduler reference (0.7791),
and no run reached 0.80. Three trials are only an initial screen, not a
completed hyperparameter search; the W&B sweep supports more agents if further
GPU time is approved. Selecting the best epoch/configuration on these same
folds is optimistic and does not estimate independent generalization.

![Three-trial Bayesian W&B sweep screen](figures/004_wandb_bayesian_screen.png)

### Decision and remaining work

Carry `zscore_clip` with ResNet18, light augmentation, dropout 0.2, and LR
`1e-4` forward as the current Train-only CV candidate. Augmentation has a
promising signal across two paired initializations, while the limited
hyperparameter probe gives no reason to change dropout or learning rate. The
matched 20-epoch probe did not support adding cosine decay, and the single
96³+mixed-precision probe did not outperform the 64³ FP32 reference.
DenseNet121 did not improve the fixed comparison across two seeds and has
been removed from the prepared Sweep; the model remains supported by the code.
Neither these peak CV metrics nor earlier experiments are robust performance
estimates. Do not add attention or evaluate Test yet.

The broad sweep is configured and has an initial three-trial screen in W&B
sweep `1nv9pl1w`; the full 24-trial search is not complete. W&B authentication
is available locally; never put credentials in the repository or chat. Continue
the sweep to shortlist settings, repeat finalists with a second model seed,
and fit the selected
candidate on all Train with official Validation for checkpoint and
operating-threshold selection. Reserve Test for one evaluation after all
decisions are frozen.
