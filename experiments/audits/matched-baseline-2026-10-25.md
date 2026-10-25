# NB-002 / NB-003 / NB-005 audit — 2026-10-25

Recommendation: run an instrumented EEGNet training-exposure comparison before
the frozen REVE comparison. Establish participant-and-image-held-out evaluation
before promoting any model for sealed transfer. The existing series is a
repeatable, very low-exposure, seen-participant reference; it does not establish
convergence or useful unseen-participant decoding.

## Evidence and limits

Inspected all three launch-time resolved YAMLs, expanded run `config.yaml`
files, retained checkpoints, cached `job.pkl` results, cached Xu2025 source
metadata, and installed NeuralBench split/training/retrieval implementations.
All three experiment records passed the workflow validator before this audit.
Checkpoint SHA-256 hashes match the ledger. No training or test replay was run.

Compact evidence is in `matched-baseline-2026-10-25.json`; reproduce with:

```powershell
.venv/Scripts/python.exe scripts/audit_matched_baseline.py experiments/audits/matched-baseline-2026-10-25.json
```

The script reads trusted local artifacts outside Git and writes only compact
evidence. Split membership is reconstructed from the cached source table and
the installed split implementation, not from a saved run-time segment manifest.
The reconstructed validation size agrees with the checkpoint's 4,227 batches.
The local environment was not pinned by a dependency/source hash at run time;
project and competition-kit commits alone do not fully identify installed
NeuralBench code. Preserve this distinction when claiming exact reproducibility.

## Resolved configuration and split

Expanded configurations differ only in `seed` and `data.seed` (33/34/35).
The split seed remains **33 for every run**. These are optimization/shuffle
replications on one fixed split, not three independent split evaluations.

Shared setup: EEGNet, 76,880 trainable parameters, 1,536 outputs; AdamW,
LR 1e-4, weight decay 0.05; OneCycleLR, maximum LR 1e-4, 10% warmup;
asymmetric ClipLoss with `norm_kind=y` and no learned temperature; batch 64;
no augmentation; 40 epochs; one window-hour per epoch; FP32; one GPU;
gradient accumulation 1; gradient clipping 1.0.

EEG is resampled to 120 Hz from the 256 Hz acquisition, with a one-second
window starting at -0.2 s, baseline [0, 0.2] in extractor configuration,
RobustScaler and clamp 20. Targets use DINOv2 giant, layer fraction 0.6667,
mean token aggregation, image size 518. These settings match across runs.

`PredefinedSplit` assigns `stim_test` to test and holds out 20% of remaining
timeline groups for validation, with random state 33.

| Split | Image events | Participants | Timelines | Unique images |
|---|---:|---:|---:|---:|
| Train | 1,065,150 | 20 | 957 | 16,540 |
| Validation | 270,466 | 20 | 243 | 16,540 |
| Test | 324,294 | 20 | 320 | 200 |

All split pairs have zero timeline overlap. All share the same 20 participants.
Train and validation share all 16,540 images; test images are disjoint from
both. Validation therefore measures new recording timelines with familiar
participants and images. Test measures unseen images with familiar participants.
Neither measures the joint participant/image transfer required by our strategy.
This is a protocol mismatch, not evidence of an implementation leak.

**Correct chance reference: 5/200 = 2.5%, not 5/250 = 2%.** The retrieval
callback warns when fewer than 250 labels exist, then uses the available labels.
Consequently the cached `_size=250` metrics equal the full-gallery metrics;
the suffix is a requested size, not proof of an actual 250-image gallery.

## Results and shared patterns

| Run | Subject-aggregated Top-5 | Pooled Top-5 | Subject-aggregated Top-1 | Test loss | Best epoch / updates |
|---|---:|---:|---:|---:|---:|
| NB-002 | 2.700% | 2.643% | 0.600% | 4.15963 | 39 / 2,280 |
| NB-003 | 2.650% | 2.608% | 0.475% | 4.16055 | 39 / 2,280 |
| NB-005 | 3.025% | 2.625% | 0.425% | 4.16041 | 39 / 2,280 |

Subject-aggregated Top-5 mean: **2.7917%**, sample SD **0.2036 percentage
points**, range **0.3750 points**. The mean exceeds chance by only **0.2917
points**. Top-1 chance is 0.5%; two seeds fall below that reference. Loss is
near ln(64)=4.1589, a useful uniform-logit batch reference, not an exact
null test for variable batch sizes and repeated image labels. These results
support weak decoding under this budget; they do not isolate its cause.

Subject aggregation averages repetitions for each participant/image pair;
it is not a held-out-participant evaluation. The 20 x 200 gallery pairs also
explain the 0.025-percentage-point increments in these scores. Seed variation
does not quantify uncertainty over new participants or new galleries.

## Training and validation curves: missing evidence

Both `csv_config` and `wandb_config` are null in every run. NeuralBench falls
back to `DummyLogger`. The inspected NB run and UID directories contain no
epoch metric histories or stdout training logs for these three runs. `job.pkl`
contains final test metrics only. The checkpoints contain weights and loop
counters, not historical loss/rank/LR series or best-monitor scores.

Therefore we cannot reconstruct train/validation curves, calculate their gap,
locate a plateau, distinguish underfitting from overfitting, or claim monotonic
improvement. A final-epoch best checkpoint is consistent with unfinished
learning, but is not proof of it. Do not invent curves from the endpoint scores.

## Checkpoint selection

All three checkpoints independently confirm epoch 39 (the 40th epoch) and
global step 2,280. Selection maximizes `val/batch_inv_norm_rank_mean`, with
early-stopping patience 5. It does not optimize full-gallery subject-aggregated
Top-5. Validation is unshuffled with batch size 64; batch-gallery metrics
depend on those local candidates and do not directly express 200-image
retrieval. The test implementation explicitly reloads `best.ckpt` before scoring.

`save_top_k=1`, `save_last=False`, and `save_weights_only=True` mean earlier
checkpoints, optimizer state and scheduler state are absent. An exact resumed
training continuation is unavailable. Longer-budget comparisons should start
fresh from the same seed, not label a weights-only restart an exact resume.

## Effective exposure and compute

Each epoch has **57 batches x 64 = 3,648 presentations**, confirmed by
checkpoint loop counters. The cap uses a ceiling, giving 1.0133 window-hours
per epoch. Over 40 epochs this is **145,920 presentations**, **40.5333
window-hours**, and **0.1370 full training-set pass equivalents**. Forty
nominal epochs are nowhere near forty passes through this dataset.

Train shuffling is enabled, with no weighted sampler. A new shuffled prefix
is consumed each epoch. Assuming independent uniform permutations, the expected
unique training-window coverage is `1 - (1 - 3648/1065150)^40`, approximately
12.82%. This is an expectation, not a measured index trace. Window-hours count
one-second training segments, not unique recording hours; windows can overlap.

Every validation pass contains 4,227 batches, versus 57 training batches
(74.16x as many). The implementation also validates before training, giving
41 validation passes if all 40 epochs complete. That is 173,307 validation
forward batches versus 2,280 optimizer updates. Validation likely dominates
the work, but batch ratios are not a wall-clock profile. Reported fit times
(2.61–2.79 hours) include pretraining validation and epoch validation, rather
than measuring optimizer work alone. GPU memory reports differ sharply across
seeds (4,380 vs 45 MiB); these are allocator measurements around fit, not
comparable end-to-end inference memory budgets.

OneCycleLR uses estimated stepping batches, so the complete LR cycle is
compressed into 2,280 updates, with roughly 228 warmup updates. Simply adding
epochs or increasing the cap also stretches the LR schedule. That must be
declared as part of the training-budget intervention.

## Proposed next experiment (not launched)

Run **an instrumented seed-33 EEGNet exposure comparison**, before spending
on a new architecture:

1. Reproduce the 1-hour/40-epoch control with persistent epoch/step CSV logs,
   train and validation loss/rank/Top-5, LR, timing, actual batches, exposure,
   exact split manifests and gallery hashes. Save best and last checkpoints
   including optimizer/scheduler state. Keep these large artifacts external.
   Logging is excluded from the cache UID, so force an actual rerun in an
   isolated results root; a cache hit would not recover missing curves.
2. Compare against **10 hours per epoch, 40 epochs**, seed 33, with the same
   data, split, model, loss, batch size, optimizer settings, selection monitor
   and validation cadence. Expected cap: 563 batches/epoch, 22,520 updates,
   1,441,280 presentations, about **1.353 training-set passes** if completed.
   This tests the larger training budget with a proportionally stretched
   OneCycle schedule; it is not a pure exposure effect at an identical LR trace.
   Keep the existing early-stop rule for comparability and record actual exposure
   if it stops early. Do not increase epoch count alone while retaining the
   tiny train/full-validation ratio.
3. Predeclare validation-curve/monitor improvement as the diagnostic decision
   signal; keep test data out of checkpoint and budget selection. Treat one-seed
   outcomes as `investigate`. If validation improves but unseen-image retrieval
   does not, prioritize fixing validation design rather than increasing budget
   repeatedly. If both losses remain flat, investigate target alignment,
   embedding/prediction variation, gradients and a tiny-subset learning check
   before trying a larger architecture. None of those failures is established
   by this audit.
4. Establish a fixed participant-and-image-held-out protocol before the REVE
   comparison or any transfer claim: disjoint train/validation/test participant
   IDs, separate validation/test image sets, train-fitted preprocessing, saved
   manifests, and full-gallery validation metrics. Existing checkpoints trained
   on all 20 participants cannot be reused as unseen-participant baselines.
   Choose the protocol in advance and train a fresh EEGNet reference; compare
   REVE with matched splits and explicit exposure/compute accounting. Replicate
   promising settings on seeds 34/35 before promotion.

This order separates the immediate training-budget question from architecture
and generalization-protocol changes. If the sole immediate objective is a
sealed-transfer benchmark rather than diagnosing the existing runs, the
participant/image-held-out EEGNet baseline takes priority; it must still include
the logging and exposure accounting above.

## Record disposition

Retain the recorded scores, checkpoint identities and historical decisions.
Qualify the promoted series as a fixed-split, low-exposure comparison reference.
Correct the chance reference in NB-002 and NB-005 and link this audit from all
three records and ledger entries. Following the user's acceptance of the
recommended seed-33 rerun, `direction.md` and `plan.md` now identify NB-006 as
the instrumented control and use the corrected chance reference. NB-006 is
prepared for manual user launch; no training was launched during preparation.
