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

## Result of the first setting

Batch validation rank selected the checkpoint, but the deciding full-gallery,
validation-only result was **5.50% Top-5**. That is 0.25 percentage points
below the paired no-dropout seed-33 baseline of 5.75%, and its
subject-aggregated mean inverse normalized rank was also lower (0.6003 versus
0.6093). We therefore reject this specific 5% zero-mask recipe without seed
34/35 replications. This does not reject all channel-dropout variants or prove
why the transfer gap exists.

The next step is the unchanged EEGNet baseline on a second predeclared strict
participant/image split. That will show whether the original three-seed result
is particular to the first two validation participants before more augmentation
tuning is considered.

## Second development split

NB-026/027 completed the unchanged seed-33 baseline on a new strict manifest:
validation participants Xu2025Alljoined/10 and /8, rather than /3 and /4. Its
full-gallery Top-5 was **4.75%**—still above the 2.5% random reference, but
below the first split's 5.50–6.25% three-seed range. One seed cannot establish
whether this difference reflects a harder participant/image split or ordinary
model-seed variation. NB-028 therefore changes only model seed to 34 while
asserting the exact NB-026 manifest, before we choose further model changes.

## What a late best epoch does and does not say

NB-022 selected epoch 29 of 30, but its terminal validation rank was only
0.000148 below the best. This shows a local late-training plateau under the
current learning-rate schedule; it does not prove that 30 epochs is universally
optimal or that further training could never help. The channel-dropout test
therefore retains the same schedule so its result is comparable.
