# Changelog

## 0.8.0 (2026-12-14): DCGR-concat

Everything new is off by default (`expansion_mode="residual"`), so 0.7.0
configurations give the same runs. `ADAILConfig.dcgr_concat(...)` and
`configs/dcgr_concat/` turn it on. See `docs/DCGR.md` section 6.

### Added

- `expansion_mode="concat"`: DER/LO2LN representation. Branch outputs are
  concatenated (512 per task) instead of being added through a gated
  projection, so the coordinates of earlier branches never change.
- `concat_classifier_init` (`"random"`, LO2LN, or `"copy"`): how the
  classifier columns of a new branch start. Prototypes and the Gaussian bank
  are lifted exactly (`lift_index`, `PrototypeBank.lift`,
  `GaussianClassBank.lift`).
- `freeze_old_classifier_weights` (concat only): old-class weights on the old
  coordinates never move again; in the stability phase every weight on the new
  branch is frozen too, so that phase trains new-class weights on the frozen
  coordinates only (LO2LN `old_weights`/`new_dim_weights`). Implemented with
  an element mask that restores values and momentum after the SGD step.
- Drift compensation lifts the teacher features in concat mode, so old-class
  Gaussians move only along the new branch.
- `ADAILConfig.dcgr_concat` / `DCGR_CONCAT_DEFAULTS`: concat + LO2LN ranking
  (10 x margin 0.4, cosine, no ordinal shrink), distillation on all samples,
  aux weight 1.0, no old-phase multipliers, no training-feature recalibration.
- Checkpoints store `frozen_feature_dim`; loading rebuilds the wider classifier.
- `tests/test_concat.py` (11 tests).

### Fixed

- The linear auxiliary head kept the fused width after `resize_classes`; it
  now keeps its own input width (one branch).

## 0.7.0 (2026-12-13): DCGR

Everything new is off by default, so 0.6.0 configurations give the same runs.
`ADAILConfig.dcgr(...)` and `configs/dcgr/` turn DCGR on. See `docs/DCGR.md`.

### Added

- `memory_quota_mode="equal"`: the same exemplar quota for every seen class.
  Adaptive quotas left frequent but hard HAM10000 classes (NV 5, MEL 7-10,
  BKL 7 exemplars of 20 on average) starved, and an old class could never win
  quota back because only its remaining exemplars are candidates.
- `class_weight_counts="effective"`: class-balanced weights, logit adjustment
  and ordinal weights use how often the active sampler draws each class. 0.6
  always used raw dataset counts on top of a balanced sampler, correcting the
  imbalance twice or three times (bias towards rare and new classes).
- `adail.rebalance`: `GaussianClassBank` (per-class mean and shrunk
  covariance, fitted once from all data of a class while it is new),
  `compensate_drift` (shift old-class Gaussians by the teacher-to-student
  feature change of their exemplars) and `recalibrate_classifier` (classifier
  refit on class-balanced real + Gaussian features).
- Trainer options `gaussian_bank`, `drift_compensation="exemplar"`,
  `recalibrate_classifier` (+ `recalib_*`), `inference_head`
  (`classifier` / `ncm` / `mahalanobis`) and `report_all_heads`
  (`head_<name>_{accuracy,balanced_accuracy,f1,old_to_new}` per task).
- Checkpoints carry the Gaussian bank.
- `scripts/synthetic_imbalance_check.py`: CPU sanity check of the ablation arms.
- `ADAIL_RetinaMNIST_DCGR_3-1_3-2.ipynb` and `configs/dcgr/ham10000_3_{1,2}.yaml`.

## 0.6.0 (2026-11-04)

Everything new is off by default, so 0.5.0 configurations give the same runs.

### Added

- `OptimConfig.head_lr` / `backbone_lr`: two SGD parameter groups, the backbone
  and everything else (classifier with its logit scale, drift aligner). LO2LN
  trains its classifier at a much higher rate than its convnet.
- `OptimConfig.base_milestones` / `incremental_milestones` / `lr_decay`: step
  decay (MultiStepLR) for the first task and for later tasks. 0.5.0 used a
  constant learning rate.
- `OptimConfig.grad_clip_value`: element-wise gradient clamp, as LO2LN applies at 5.
- Epoch logs record the learning rate of every group (`epoch_logs[i]["lr"]`).
- `ADAILConfig.save_logits`: the trainer keeps the masked test logits of every
  task (`ADAILTrainer.logit_records`, written by `save_logit_records(dir)` as
  `task_<t>_<split>.npz`) together with the training samples per class of that
  task. `evaluate(..., return_logits=True)` and `record_logits(...)` let callers
  store other splits the same way.
- `adail.calibration` (NumPy only): post-hoc logit adjustment
  `z - tau * log(prior)`, confusion matrices rebuilt with the original class ids,
  and `select_tau` to pick one tau on validation for a set of runs.
  `scripts/calibrate_logit_adjustment.py` is the command-line front end.

## 0.5.0 — 2026-10-13

### Fixed

- The old-vs-new margin ranking loss now compares raw cosine similarities
  (`ranking_space="cosine"`, the new default) like LO2LN. 0.4.0 applied the margin
  to logits already multiplied by the cosine scale (about 10), so a margin of 0.2
  was effectively 0.02. `ranking_space="logit"` restores the old behaviour.
- During the `old` phase the new-class classifier rows now really stay put: their
  values and momentum are restored after `optimizer.step()`. Zeroing their
  gradient, as 0.4.0 did, still let SGD momentum and weight decay move them.
- `history["average_accuracy"]` is task-weighted and is not the quantity LO2LN
  reports. The new `history["average_incremental_accuracy"]` is sample-weighted,
  and `adail compare-results` now uses it (rebuilt from `seen_accuracy` for 0.4.0
  histories).
- `ADAILNet.resize_classes` exists again (grow or shrink classifier and prototype
  bank); `expand_classes` uses it. Its test no longer assumes a classifier bias.
- Memory updates kept every candidate image in RAM (current task + memory; on
  HAM10000 about 3.6 GB per run when the nv class arrives). With
  `replay_reaugment` or `train_eval_dataset`, candidates are now referenced by
  dataset index and only the selected exemplars are loaded.
- Import ordering flagged by ruff in `metrics.py` and `trainer.py`.

### Added

- `replay_fraction_mode="proportional"`: balanced replay gives memory `n_old / n_seen`
  of each batch, so every seen class gets about the same number of slots instead of
  the new class always taking half.
- `replay_epoch_length="pool"`: an epoch is one pass over current data plus exemplars
  at the full batch size, instead of growing with the size of the newest class.
- `replay_reaugment=True`: exemplars are stored as indices into the training dataset
  and reloaded through its random training transform on every replay. Candidate
  images are then no longer held in RAM during memory updates. After loading a
  checkpoint, set `trainer.memory.source_dataset` before replaying.
- `memory_budget="per_seen_class"`: keep `(memory_size // num_classes) * n_seen`
  exemplars, the budget of LO2LN/iCaRL with fixed memory per class.
- `fit_scenario(..., train_eval_dataset=...)`: the training samples under the
  evaluation transform, used for weight imprinting, the prototype refresh and
  exemplar scoring instead of randomly augmented views.
- Per-task `seen_balanced_accuracy` and `old_to_new_confusion` (share of old-class
  test samples predicted as the task's new classes), and
  `history["average_old_to_new_confusion"]`.
- `ADAILNet.forward_details` returns `cosine_logits` (unscaled similarities).

### Removed

- `HERDING_METHOD_SUMMARY.md`, `INTEGRATION_AUDIT_COMPLETE.md`,
  `KAGGLE_DEPLOYMENT_GUIDE.md`, `test_herding_integration.py`,
  `test_herding_memory.py` and `verify_herding_implementation.py`. They described
  or exercised an on-disk exemplar cache (`cache_dir`, `memory_cache_dir`,
  `export_exemplars`, `cleanup`) that is no longer part of ADAIL and could not run.
- `update.md`, whose content is now `README.md`.

### Compatibility

- All new options except `ranking_space` default to the 0.4.0 behaviour. The A2
  arm (no ranking loss) stays bit-identical to ADAIL-A2
  (`ADAIL-A2/scripts/verify_equivalence.py`).

## 0.4.0 — 2026-08-19

### Added

- Selectively expandable ResNet-18 high-level branches with gated residual fusion.
- Alternating new/stability training phases.
- Cosine classifier, learned scale, and prototype weight imprinting.
- Class-balanced focal, logit distillation, auxiliary, and old/new margin ranking losses.
- Class-balanced replay batch sampler with explicit memory flags.
- Hybrid herding, uncertainty, and diversity exemplar selection.
- Per-epoch phase/loss logs and representation branch count in training history.
- `ADAILNet.from_config` to keep YAML and architecture construction synchronized.
- Unit and integration coverage for the enhanced components.

### Fixed

- Mixed `int`/tensor/array labels now collate consistently as `torch.long`.
- Prototype separation now backpropagates through live batch features.
- Text progress bars no longer require Jupyter widget models.
- Epoch and phase numbers are printed explicitly.
- New checkpoints are compatible with PyTorch 2.6 `weights_only=True` loading.
- Adaptive memory redistributes quota that cannot be filled by a sparse class.

### Compatibility

- Existing 0.3.0 YAML files remain valid through default values.
- The checkpoint loader accepts the legacy ADAIL `Exemplar` safe global.

