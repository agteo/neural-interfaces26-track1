# General experiment direction

This is the high-level strategy for Track 1. It explains *why* experiments
are ordered as they are. `plan.md` contains the actionable run sequence and
`ledger.csv` records individual results.

## North star

Given one EEG epoch recorded while a person views an image, predict that
image's 1,536-dimensional DINOv2 embedding well enough that the true image
appears in the top five retrieved candidates.

The sealed challenge is not only image decoding. It requires transfer to both
unseen images and unseen participants, using a 32-channel Emotiv acquisition
protocol. A useful experiment is one that increases confidence in that kind of
transfer.

## Direction 1 — establish a reproducible baseline

Start with the smallest complete real-data loop:

```text
Xu2024Alljoined + EEGNet + one seed
→ retained checkpoint
→ submission wrapper reload
→ one real warm-up upload
```

This phase is successful when the full pipeline works, even if the score is
modest. Do not change the model or preprocessing until the checkpoint, metric,
and submission package are all reproducible.

## Direction 2 — match the sealed setting

Move to `Xu2025Alljoined` / Alljoined-1.6M after the first baseline works.
It is the closest public match to the sealed cohort: 32 channels, 256 Hz, and
the same image-viewing acquisition protocol.

The first question is not “what architecture is best?” It is:

> Can the unchanged baseline produce stable results on the matched public
> dataset across several seeds?

Use seeds 33, 34, and 35 before interpreting a small score difference as an
improvement.

## Direction 3 — test one source of improvement at a time

Before changing architecture, establish whether the current EEGNet budget is
adequate. The matched three-seed series used only 0.137 dataset pass equivalents
per run, and its learning curves were not retained. Similar endpoint scores
across seeds do not establish convergence.

The next steps are:

1. Complete `NB-006`, an instrumented seed-33 control at the original
   one-window-hour-per-epoch, 40-epoch budget. Retain train/validation curves,
   learning rates, actual exposure, split manifests and full best/last checkpoints.
2. Use that control to guide a seed-33 comparison at ten window-hours per epoch,
   retaining 40 epochs and the other training settings. If completed, this is
   approximately 1.35 dataset passes. Declare the proportionally stretched
   OneCycle schedule as part of the budget change. Use validation evidence for
   decisions; do not select budgets or checkpoints on test scores.
3. If curves remain flat, check learning mechanics and target alignment before
   spending on another architecture. Replicate promising settings on seeds 34
   and 35; a single-seed diagnostic remains `investigate`.
4. Establish a fresh EEGNet baseline with joint participant/image holdout before
   the REVE comparison or any claim about sealed transfer.

After these diagnostics, compare one modeling change at a time:

1. A frozen REVE foundation-model probe.
2. EEGNet regularization or augmentation, such as channel dropout.
3. Broader permitted public-data pretraining followed by Alljoined fine-tuning.
4. A small ensemble only if component models make different errors and the
   combined model stays within the inference budget.

Hold the dataset, split, seed list, metric, and training budget fixed whenever
possible. A result that changes all of those at once is a new baseline, not a
useful comparison.

## Direction 4 — validate for the real generalization problem

Prefer full-set, subject-aggregated retrieval results over training loss or
batch-only metrics. The main internal metric is:

```text
test/full_retrieval/top5_acc_subject-agg
```

Warm-up scores are valuable for checking the submission contract, but should
not become the only model-selection signal because the sealed cohort differs
in both participants and acquisition hardware.

The existing matched-data split shares all 20 participants across train,
validation and test. Validation also shares the training images. Subject
aggregation averages repetitions; it does not imply participant holdout.
The new transfer protocol must predeclare disjoint participant groups and
separate validation/test image sets, persist their manifests, and use
full-gallery validation metrics for selection. Models trained on all 20
participants cannot serve as unseen-participant baselines.

## Direction 5 — preserve reproducibility from the first real run

Every promoted model must have:

- a retained checkpoint;
- the exact project and competition-kit commits;
- a human-authored and resolved configuration;
- persisted learning curves, actual optimizer updates and training exposure;
- exact split/gallery manifests and installed package/source provenance;
- declared datasets and an approximate compute estimate;
- results across comparable seeds; and
- a tested submission package.

This is part of competitive quality, not paperwork: top submissions can be
audited and replayed.

## Current position

Historical evidence: EEGNet runs on `Xu2024Alljoined` completed for seeds 33,
34, and 35, with subject-aggregated Top-5 scores from about 2.8% to 4.3%.
Their checkpoints were deleted, so they are references rather than reusable
models.

The reproducible mechanics baseline (`NB-001`) and 63-channel warm-up package
baseline (`NB-004`) are complete. `NB-004` passed an official local package
replay.

The matched 32-channel EEGNet baseline is complete across three predeclared
seeds. `NB-002`, `NB-003`, and `NB-005` reached subject-aggregated Top-5
accuracies of 0.0270000007, 0.0264999997, and 0.0302499998. Their mean is
0.0279166667, sample standard deviation is 0.0020361318, and range is
0.0037500001. The mean is only modestly above the 200-candidate random
reference of 0.025 (corrected by the 2026-10-25 artifact audit).

Retain this three-seed series as a low-exposure, seen-participant comparison
reference. The next experiment is NB-006: an instrumented seed-33 rerun at the
original one-hour/40-epoch budget, with launch controlled by the user. The audit found only
0.137 dataset pass equivalents per run and no persisted learning curves.
Use the logged control to guide a larger-exposure comparison before REVE.
Establish joint participant/image holdout before promoting sealed-transfer
performance; the existing split shares all 20 participants across partitions.
See [the audit](audits/matched-baseline-2026-10-25.md).

NB-006 launch preparation exposed a Windows path-length failure before training.
The launcher now uses compact artifact paths and direct Python logging; its
configuration and artifact-path preflight passed. This is a launch fix, not an
experimental result. The run record remains the source for its eventual status
and metrics; no larger-budget run is queued automatically.
