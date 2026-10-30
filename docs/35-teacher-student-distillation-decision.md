# 35 — Teacher/student distillation decision

## Decision

After NB-057, test **born-again self-distillation** on the strict
Xu2025 EEGNet branch. This is a training-only change. It does not change the
single-trial, stateless inference model or use validation/test examples while
training.

The proposed sequence is:

1. **NB-058 — train:** load a frozen copy of the retained NB-055 EEGNet as a
   teacher and train a fresh student EEGNet on the exact NB-055 strict
   manifest.
2. **NB-059 — evaluate:** run the normal validation-only 200-image
   full-gallery retrieval evaluation on NB-058's selected physical checkpoint.

NB-057 has completed as a separate 63-channel submission-branch test at 16.15%
public Top-5. Its seed-34 replication is scheduled after this strict-branch
sequence; its result is not a comparator for strict Xu2025 validation.

## Why this is a useful next hypothesis

NB-055/NB-056 is the strongest fully matched strict EEGNet result currently
retained: 8.00% subject-aggregated validation Top-5 on the second strict split.
It already uses the promoted input recipe:

```text
existing preprocessing
  -> per-window, per-channel temporal normalization
  -> zero the leading 24 of 120 samples
  -> EEGNet
```

Self-distillation asks whether its learned *relative* predictions contain useful
information beyond the fixed DINOv2 target for a fresh student. It changes the
training objective, rather than architecture, preprocessing, split, exposure,
or inference contract.

This is not AlphaGo-style self-play and not a replacement for the ordinary
retrieval target. The fixed DINOv2 image embedding remains the ground-truth
training target. The teacher supplies an additional, soft training signal.

## First result and revised test

NB-058/NB-059 tested the first implementation with teacher coefficient 0.25
and temperature 0.07. Its strict full-gallery Top-5 was 7.50%, below the
matched NB-056 baseline's 8.00%. This rejects that exact recipe, but not
distillation in general: the selected-event raw KL was only 0.0000900 beside
retrieval loss 4.1016. Its weighted contribution was therefore negligible.

NB-060 is a read-only calibration of those retained values. It predeclares
weight 1,000 for one further meaningful paired run: this makes the teacher
term about 2.19% of retrieval loss, close to the 2% target. The next student
will use model/data seed 34 and be compared with its existing matched
normalized-and-masked baseline, NB-051/NB-052 at 7.75%. Do not explore more
weights on this same split.

## What runs in NB-058

For each training batch, the same transformed EEG windows go to two models:

```text
EEG window -> normalization -> 24/120 mask
                              |-> frozen teacher -> teacher embedding
                              `-> trainable student -> student embedding
```

The teacher is loaded once from NB-055, set to evaluation mode, and evaluated
under `no_grad`. It receives no gradients, has no optimizer, and is never
saved into the student's submission checkpoint.

The proposed first loss is:

```text
student loss = ordinary EEG-to-DINOv2 retrieval loss
             + 0.25 × distillation KL loss
```

The KL term compares the teacher's and student's **soft similarity distributions
over the targets present in the current training batch**, using a fixed 0.07
temperature. It is deliberately not described as a distribution over the full
validation gallery: that gallery is not available as a training-batch loss and
must remain an evaluation-only measurement.

## Controlled NB-058 setup

- Teacher: NB-055 `selected.ckpt`, physical epoch 25 / step 14,638, SHA-256
  `81ae536bb6ab59aff1df0246ae1eb10767da040456d3b65cfc8ea63cba5078b5`.
- Student: fresh randomly initialized EEGNet.
- Dataset and split: cached public Xu2025Alljoined, exact NB-026/NB-055 second
  strict participant/image manifest.
- Seeds: model=33, data-order=33, split=34.
- Fixed training: 30 epochs, 10 data-window-hours per epoch, batch size 64,
  zero DataLoader workers, existing optimizer/schedule and checkpoint policy.
- Only changed factor: frozen-teacher distillation loss during training.
- Selection: existing validation rank proxy; decision metric: separate
  subject-aggregated full-gallery Top-5.
- Comparator: NB-056's matched 8.00% subject-aggregated Top-5, plus its
  inverse-normalized mean rank of 0.6782036.

One result is an `investigate`, not a promotion. A promising result must be
replicated before becoming the strict baseline.

## Implementation and safety requirements

NB-058 must preflight that the teacher checkpoint exists, has the expected
EEGNet state, loads strictly, has a matching 1,536-dimensional output, and
uses the same manifest and transform contract as the student. Its artifact
must record the teacher path, SHA-256, epoch, step, loss weight, temperature,
and transform order.

It must retain full-state `last.ckpt` checkpoints and provide both
`--resume <checkpoint> --check-only` and `--resume <checkpoint>` paths. On a
resume, the launcher reconstructs the frozen teacher before Lightning restores
the student's model, optimizer, scheduler, epoch, and global step. No resume
may silently change the teacher or manifest.

NB-059 is evaluation only: it loads the selected student checkpoint, recreates
normalization then masking, and passes only `loaders['val']` to the full-gallery
evaluator. It needs no optimizer resume.

## Why RL is not the next decoder change

The decoder has direct paired supervision: an EEG window and its DINOv2 image
embedding. Its ordinary loss is differentiable, whereas Top-5 reward would be
coarse and noisy. Reinforcement learning would therefore be a less
sample-efficient way to train this model on a one-GPU, limited-run budget.

An RL-style environment may later be useful for **research operations**: an
agent could propose a pre-approved configuration change and receive a reward
from a held-out, full-gallery result minus compute and stability penalties. It
should not autonomously optimize repeatedly on these two development splits;
that would overfit experiment selection. First accumulate more comparable
results and add read-only uncertainty/proxy-calibration analysis.
