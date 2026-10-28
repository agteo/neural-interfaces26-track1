# NB-050: high-exposure, submission-compatible EEGNet

## Why this branch exists

The stronger Xu2025 models use 32 EEG channels, while the current submission
runner supplies 63 channels. Their checkpoints therefore cannot be loaded by
the submission interface. NB-004 was our valid 63-channel Gifford2022Large /
THINGS-EEG2 baseline, but it trained with only one data-window-hour per epoch
and reached 3.50% public subject-aggregated Top-5.

NB-050 tests whether the most successful training idea from NB-015—ten
data-window-hours per epoch—also improves the model family that can actually
be submitted.

## What changed and what stayed fixed

| Fixed from NB-004 | Changed in NB-050 |
|---|---|
| 63-channel Gifford2022Large data contract | Exposure: 1 → 10 data-window-hours per epoch |
| EEGNet with 1,536 output features | |
| Model seed 33 and data seed 33 | |
| 40 epochs, default predefined image split, zero workers | |
| Optimizer, scheduler, validation selection, and public test evaluation | |

## Verified result

NB-050 reached **13.60%** subject-aggregated full-gallery Top-5, compared with
NB-004's **3.50%**. That is a 10.10 percentage-point absolute improvement on
the same public submission-compatible branch.

The checkpoint has 63 input channels and can therefore be packaged for the
current submission interface after an official local replay. It must not be
confused with the 32-channel NB-015 checkpoint, despite their similar public
Top-5 percentages.

The resulting upload package is `results/NB-050/NB-050-seed33.zip` (SHA-256
`5645b6ccf527efdf88b0d64a79da13dbefcf975c80c01b7f4d07faf483028cc7`). A direct
63×120 loader-and-forward replay strictly loaded its weights and returned a
finite 1,536-dimensional embedding. The official BenchOpt replay remains the
final upload gate because its local competition-kit runner is not available in
this workspace.

## Resume and checkpoint bookkeeping

The laptop froze late in the first attempt. NB-050 resumed safely from its
full-state epoch-37 checkpoint and repeated the unfinished work. The physical
checkpoint evaluated for the final score is `best.ckpt`, epoch 38 / step
21,957, SHA-256:

```text
ab8edb9b9247821bcfad746a4db39acf2f6964330c5981f05218880aa968f304
```

The Lightning callback reported a slightly later best proxy at epoch 39, but
its serialized file remained epoch 38. This is the previously observed
checkpoint bookkeeping offset. We identify the evaluated model by its physical
file and checksum, not callback epoch labels.

## What this does and does not establish

It establishes a strong, single-seed public candidate for the 63-channel
submission branch and a successful transfer of the high-exposure training
idea. It does not estimate the sealed score or prove that this recipe is stable
across seeds. The immediate operational gate is a local official
submission-package replay; only a passed replay earns an upload.
