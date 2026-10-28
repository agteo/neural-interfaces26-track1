# Strict-transfer progress: NB-026 through NB-034

This document closes the narrative gap after the initial strict-baseline and
channel-dropout summaries. It records what the later strict-split work actually
established, what it did not establish, and why NB-034 is not yet a 30-epoch
ATCNet candidate.

## Constant evaluation discipline

Every full-retrieval score below uses a development-only protocol: 16 training
participants and training images, two held-out validation participants, and a
separate 200-image validation gallery. The two reserved test participants and
their 200-image gallery were not passed to any evaluator. With 200 candidates,
random Top-5 accuracy is 2.5%.

## Second strict split: baseline variability

NB-026/027 repeated the unchanged EEGNet baseline on a second predeclared
participant/image partition. Model seed 33 reached 4.75% validation Top-5.
NB-028/029 changed only the model seed to 34 while asserting the exact same
manifest, reaching 5.75%. The two-seed mean is 5.25%.

That result is compatible with the first split's three-seed mean of 5.83%, but
the small sample does not prove that either split is intrinsically easier. It
does establish that the strict EEGNet signal remains above the 2.5% chance
reference across more than one participant/image partition.

## The timing-mask result

NB-030/031 tested a narrow question: after the existing preprocessing, zero
the first 24 of 120 samples (the -0.2 to 0.0 second pre-image interval) in
every training and evaluation forward pass, while preserving the full input
shape and every other strict seed-33 setting.

| Development split | Unmasked Top-5 | Masked Top-5 | Difference |
|---|---:|---:|---:|
| Split seed 33: NB-019 vs NB-031 | 5.75% | 6.25% | +0.50 points |
| Split seed 34: NB-027 vs NB-033 | 4.75% | 7.00% | +2.25 points |

The direction replicated across the two predeclared splits, so the exact
24/120 mask is worth retaining as an investigated component. It is not a
seed-robust model promotion: both masked results used model seed 33, and the
validation groups are small. This does not justify searching more mask widths
before testing a larger modeling idea.

## NB-034: ATCNet technical smoke test

NB-034 replaced EEGNet with ATCNet while retaining the first strict manifest,
model/data seed 33, high exposure, zero-worker loading, and the 24/120 mask.
It completed three epochs (1,689 updates) in 211.15 seconds, kept complete
resume checkpoints, and stayed within the laptop's reported memory budget.
The initial validation rank was 0.4993038; the best curve value was 0.5012522
at epoch 1 / step 1,126. No full-gallery retrieval ran, by design.

This verifies mechanics, not efficacy. ATCNet warned that its published
defaults need at least 616 samples, while this task provides 120. The library
therefore automatically scaled its kernels, pools, sliding windows, and TCN
kernel by about 0.19. The resulting model had 65,904 parameters—less than the
strict EEGNet's 76,880—so it is not a credible test of the intended stronger
spatial-temporal architecture. A 30-epoch run of that auto-scaled default
would answer the wrong question.

The initial candidate-selection telemetry also exposed a sequencing detail:
the runner read a previous validation metric at `on_validation_epoch_end`.
The retained curve and checkpoint state identify the physical best candidate
correctly for NB-034; future strict runs now log at `on_validation_end`, after
the metrics are finalized. This is a provenance repair, not a change to any
reported full-gallery score.

## Recommended next decision

Before a 30-epoch ATCNet comparison, define an explicit configuration for a
120-sample (one-second) input rather than letting the library silently scale a
long-window design. Keep the same strict split, mask, optimizer, exposure, and
model seed for its first controlled run. Only after that configuration is
technically sound should it receive the full 30-epoch budget and a
validation-only full-gallery retrieval evaluation.

Source records: [NB-026](../experiments/configs/NB-026.md),
[NB-027](../experiments/configs/NB-027.md),
[NB-028](../experiments/configs/NB-028.md),
[NB-029](../experiments/configs/NB-029.md),
[NB-030](../experiments/configs/NB-030.md),
[NB-031](../experiments/configs/NB-031.md),
[NB-032](../experiments/configs/NB-032.md),
[NB-033](../experiments/configs/NB-033.md), and
[NB-034](../experiments/configs/NB-034.md).
