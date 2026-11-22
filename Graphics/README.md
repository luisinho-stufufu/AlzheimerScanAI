# Graphics

Store project visualizations here. Chart text, titles, axes, legends, and
captions must be in English so figures are presentation-ready. Each chart
should state its population, unit of analysis, and relevant limitations.

- `CDR_distribution.svg`: OASIS-1 unique-subject CDR distribution at baseline.
  "Missing CDR" denotes an unavailable label, not a clinical class.
- `binary_split_distribution.svg`: subject counts by binary CDR class and
  train/validation/test split, restricted to subjects with a locally available
  processed T1 volume.
- `3d_experiment_pipeline.svg`: leakage-safe preparation, grouped cross-validation,
  model search, and held-out evaluation workflow. Train-CV, official Validation,
  and one-time Test evaluation are complete; the 64³ evaluation remains exploratory.
- `project_phases.svg`: project timeline separating completed data and model
  experiments, completed Validation/Test and Grad-CAM demo, and the planned LLM interface.
- `dataset_journey.svg`: subject counts from OASIS-1 baseline records through
  clinical/image eligibility and the final subject-level splits.
- `data_preparation_pipeline.svg`: MRI masking, Train-fitted normalization,
  3D resizing, Train-only augmentation, grouped CV, and held-out evaluation.
- `final_project_vision.svg`: completed small Grad-CAM demo and planned grounded
  LLM interface with research-use, privacy, and interpretation safeguards.
- `../outputs/gradcam/final_seed44/layer2/`, `layer3/`, and `layer4/`:
  native-grid exploratory Grad-CAM overlays for the same two Validation
  examples, with shared central slices per subject; interpolation adds no
  attribution detail and the maps are not clinical localization.
- `../docs/experiments/figures/001_baseline_pilot_curves.png`: actual mean-fold
  training and validation curves from the initial exploratory pilot. That run
  included signal outside the brain mask and is marked non-comparable in the
  experiment report; use the controlled masked-run plot there for comparisons.
- `../docs/experiments/figures/001_masked_preprocessing_comparison.png`: actual
  8-epoch curves for masked baseline versus masked z-score + clipping, using
  identical Train-only subject-grouped CV.
- `../docs/experiments/figures/001_extended_masked_comparison.png`: actual
  12-epoch curves for masked baseline (seed 42) and masked z-score + clipping
  (seeds 42 and 43) under Train-only subject-grouped CV.
- `../docs/experiments/figures/001_regularization_probes.png`: actual 12-epoch
  ROC-AUC and loss curves for four `zscore_clip` regularization settings under
  fixed, Train-only subject-grouped CV; exploratory and not an unbiased
  performance estimate.
- `../docs/experiments/figures/001_clahe_comparison.png`: actual grouped-CV
  curves for CLAHE versus `zscore_clip` with the same folds and model seeds.
- `../docs/experiments/figures/001_fixed_fold_initialization_replication.png`:
  actual 12-epoch curves from two `zscore_clip` runs with identical subject
  folds and minibatch order, varying only model initialization seed.
- `../docs/experiments/figures/001_3d_augmentation_comparison.png`: actual
  matched 12-epoch grouped-CV curves comparing mild 3D augmentation against
  the unaugmented baseline for two model seeds.
- `../docs/experiments/figures/001_augmentation_hyperparameter_probe.png`:
  actual grouped-CV AUC curves and peak-AUC comparison for the bounded
  dropout/learning-rate probe; two seeds for the reference and dropout 0.3,
  one seed for LR `3e-4`; exploratory only.
- `../docs/experiments/figures/001_resnet_densenet_architecture_probe.png`:
  actual 12-epoch grouped-CV curves for ResNet18 and DenseNet121 under matched
  Train-only settings; two model seeds per architecture, exploratory only.
- `../docs/experiments/figures/002_cosine_scheduler_probe.png`: actual
  20-epoch grouped-CV ROC-AUC, validation-loss, and learning-rate curves for
  matched ResNet18 runs with and without cosine decay; one model seed,
  exploratory only.
- `../docs/experiments/figures/003_resolution_amp_probe.png`: actual
  12-epoch grouped-CV curves comparing the 64³ FP32 control with a 96³
  mixed-precision run; one model seed and two changed factors, exploratory only.
- `../docs/experiments/figures/004_wandb_bayesian_screen.png`: peak
  mean-fold ROC-AUC from three valid Bayesian W&B trials versus the
  20-epoch unscheduled reference; one model seed and exploratory only.
- `../docs/experiments/figures/005_experiment_results_summary.svg`: summary
  of controlled exploratory comparisons across preprocessing, augmentation,
  architecture, dropout, scheduler, resolution, and the initial W&B trials.
- `../outputs/data_qc/train_brain_mask_visual_check.png`: local spot-check of
  brain-mask contours for four Train subjects across three planes; not a full
  anatomical validation and excluded from model selection.
