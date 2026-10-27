# Strict EEGNet baseline and the first channel-dropout test

## What is now established

The strict protocol holds out both people and images: 16 training participants,
two validation participants, and two reserved test participants, with disjoint
16,340 / 200 / 200 image galleries. The reserved test loader was not used in
any of the following measurements.

| Model seed | Training run | Validation retrieval run | Subject-aggregated Top-5 |
|---:|---|---|---:|
| 33 | NB-018 | NB-019 | 5.7500% |
| 34 | NB-020 | NB-021 | 5.5000% |
| 35 | NB-022 | NB-023 | 6.2500% |

The three-seed mean is **5.8333%** and the sample standard deviation is
**0.3819 percentage points**. The 200-image random Top-5 reference is 2.5%.
This is a stable enough public validation baseline for controlled comparisons,
but it is not proof of generalization across all unseen participants: every
seed uses the same two validation participants.

## Why channel dropout is next

NB-024 tests one limited hypothesis: the model might rely too heavily on some
training-participant channel patterns. It does not assume that this is the
cause of the remaining error; subject-specific signal statistics, timing, and
target representation are other plausible factors.

During training only, each of the 32 preprocessed EEG channels is independently
zeroed with probability 0.05. That is 1.6 channels expected per example. A
single mask is expanded across time, so a selected channel is absent for the
whole EEG window. Validation and retrieval data are unmodified.

The run keeps the strict manifest, model seed 33, optimizer, ordinary model
dropout, exposure (30 epochs and ten window-hours per epoch), and
checkpoint-selection policy fixed. It deliberately has no short performance
gate: regularization can improve generalization while slowing early learning.

## How it will be judged

Batch validation rank continues to select the checkpoint, exactly as in the
baseline, but it is not the success criterion. A separate full-gallery,
validation-only retrieval run will compare the selected checkpoint with the
paired seed-33 baseline of 5.75% Top-5. A promising one-seed result must then
be repeated with model seeds 34 and 35. If it survives those replications, the
next question is an additional predeclared participant split—not more tuning on
the same two validation people.

## What a late best epoch does and does not say

NB-022 selected epoch 29 of 30, but its terminal validation rank was only
0.000148 below the best. This shows a local late-training plateau under the
current learning-rate schedule; it does not prove that 30 epochs is universally
optimal or that further training could never help. The channel-dropout test
therefore retains the same schedule so its result is comparable.
