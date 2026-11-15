# 37 — Held-out-image audit and next research directions

Written 2026-11-13 as a handover. Read this first, then
`experiments/configs/NB-097.md` for the runs, rules and commands.

## Summary

- **The development metric has been rewarding image memorization.** The
  large-gallery metric (`docs/36`) queries unseen participants on 16,740
  images, but the model trained on 16,340 of them through other participants.
  The sealed set has new participants **and new images**.
- **On the 400 images the model never saw, only two changes since NB-078
  helped:** the wide network with a longer schedule (NB-082/083) and Gifford
  pretraining (NB-079). Learning rate 3e-4, repetition averaging and batch
  256 gained on training images only; repetition averaging is slightly worse
  on held-out images.
- **Best recipe for new images is NB-079's**, not NB-092/NB-094. The held
  upload candidate, the NB-085 average, is the right package.
- **New decision metric:** `scripts/lg_heldout.py`, set `test_held_4rep`. It
  re-scores saved predictions on held-out images only, with no GPU.
- **Next directions,** in order: time resolution of the encoder (NB-097,
  launcher ready), whether held-out retrieval peaks early in training
  (HO-002, no training), a raw-EEG ridge reference, a regression term in the
  loss, another encoder family, and more distinct images for pretraining.

## The audit (HO-001)

`scripts/lg_heldout.py` splits each saved evaluation's queries by whether the
image was in the model's training images, read from the run's own split
manifest. Every query is still ranked against all 16,740 images.

| Set | Images | Repeats averaged | Role |
|---|---:|---:|---|
| `seen` | 16,340 | about 4 | what the old metric mostly measured |
| `val_held` | 200 | about 4 | held out; 800 queries, too few for Top-k |
| `test_held_allrep` | 200 | about 81 | held out; the Xu2025 public test images |
| `test_held_4rep` | 200 | 4 | the same images as disjoint groups of 4 repeats: about 16,000 pseudo-queries. **Decision metric** |
| `test_held_1rep` | 200 | 1 | the same images, single trials |

The 200 test images were removed from Gifford pretraining as well
(`scripts/prepare_nb079.py` asserts it), so they are unseen by every stage.

### Where each model stands (multiples of chance)

Four participants (/13, /20, /11, /5) unless noted. Artifacts:
`results/LG-compare/HO-001/heldout.json`, log `results/LG-compare/ho-001.log`.

| Model | Seen Top-5 | Seen Top-100 | Held-out 4-rep Top-5 | Held-out 4-rep Top-100 [95%] | Held-out 4-rep invNR |
|---|---:|---:|---:|---:|---:|
| NB-078 (2 participants) | 3.5× | 3.09× | 0× | 1.74× [0.9, 2.8] | 0.6445 |
| NB-083 (2 participants, uploaded) | 7.0× | 5.50× | 8.8× | 5.48× [3.8, 7.5] | 0.7293 |
| NB-084 | 9.4× | 6.44× | 7.3× | 4.98× [3.4, 6.9] | 0.7320 |
| NB-079 average | 10.2× | 7.08× | 7.7× | 5.87× [4.1, 7.8] | 0.7433 |
| NB-093 | 11.3× | 7.29× | 8.0× | 5.96× [4.2, 8.0] | 0.7432 |
| NB-092 | 12.0× | 7.51× | 7.7× | 6.00× [4.4, 7.8] | 0.7378 |
| NB-094 | 12.7× | 7.65× | 5.4× | 6.00× [4.4, 7.9] | 0.7385 |

From NB-084 to NB-094, Top-5 on training images rose from 9.4× to 12.7×
chance. On held-out images it did not rise (7.3× to 5.4×, inside the noise).

### Past decisions re-judged on held-out images

Paired differences on `test_held_4rep`, resampling images (2,000 resamples).

| Change | Seen Top-100 | Held-out Top-100 [95%] | Held-out invNR [95%] | Reading |
|---|---:|---:|---:|---|
| NB-083 − NB-078: wide network, 3 passes | +470 | +179 [+97, +267] | +0.085 [+0.074, +0.096] | real |
| NB-084 − NB-083: width doubled again | +72 | +13 [−27, +51] | +0.007 [+0.003, +0.011] | small |
| NB-079 avg − NB-084: Gifford pretraining | +250 | +85 [+40, +131] | +0.011 [+0.008, +0.014] | **real, about +18%** |
| NB-093 − NB-079 avg: learning rate 3e-4 | +84 | +9 [−34, +52] | −0.0001 [−0.002, +0.002] | none |
| NB-092 − NB-093: repetition averaging | +86 | +4 [−52, +59] | −0.005 [−0.009, −0.002] | slightly worse |
| NB-095 − NB-093: 6e-4 with averaging | +63 | +18 [−47, +76] | −0.006 [−0.010, −0.002] | slightly worse |
| NB-094 − NB-079 avg: all recipe tuning | +222 | +13 [−56, +81] | −0.005 [−0.010, −0.0001] | none to slightly worse |
| NB-088 − NB-079 avg: augmentation + soft targets | −116 | −88 [−155, −26] | −0.008 [−0.013, −0.004] | rejection stands |
| NB-087 − NB-079 avg: Gifford co-training | −278 | −38 [−118, +37] | −0.002 [−0.006, +0.002] | hurt training images; neutral on held-out |
| NB-085 avg − NB-079 avg: final model (3 participants) | −25 | −11 [−47, +27] | −0.003 [−0.006, −0.001] | equivalent at Top-k |

The one sealed comparison we have already hinted at this: NB-083 gained
2.1× on the old metric against NB-078 but 1.43× sealed. The held-out set
cannot refine that pair (two participants, and NB-078 is near chance there).

### Repeats matter more than any recipe change

Held-out Top-100 for the NB-079 average is 2.6× chance on single trials,
5.9× with 4 repeats averaged and 19.5× with 81. The sealed repeat count is
private. `docs/36` estimated about 134,000 sealed queries for 11
participants, which suggests few repeats per image, so the 4-repeat set is
the closest proxy. That is an inference, not a fact.

### Limits of the audit

- **200 images.** A paired Top-100 difference resolves to about ±10% and
  invNR to about ±0.003. Changes smaller than that are invisible, which is
  acceptable: the gap to the leader is about 2×.
- **Pseudo-queries are correlated** within an image, so intervals resample
  images, not queries.
- **The 200 test images were shown about 81 times each.** Their trials may
  differ from ordinary 4-repeat trials in ways not checked here (block
  structure, adaptation).
- **One cell, one seed.** NB-078 and NB-083 were evaluated on two
  participants only.

## What this changes

1. **Decision metric.** Judge on `test_held_4rep` (paired Top-100 and invNR,
   images resampled). Report `seen` next to it; a gain on `seen` alone is
   memorization and does not count.
2. **Recipe.** The base recipe for new work is NB-079 (Gifford pretraining,
   max learning rate 1e-4, no repetition averaging). NB-093's rate is a tie
   on held-out images and may be kept; repetition averaging should be dropped.
3. **Upload.** The NB-085 average (NB-079 recipe, 17 participants) is the
   package to upload. Gifford pretraining is worth about +18% Top-100 on
   held-out images over the uploaded NB-083 family. There is no case for a
   final model of NB-092/NB-094. The user decides when to upload.
4. **"Signal-limited" (NB-090) needs a caveat.** That reading came from the
   old metric with the same encoder. It showed this network gains little from
   a participant's own data; it did not show the EEG holds no more
   information.

## Directions, in recommended order

Each is one change against a named baseline, judged by the rule in
`experiments/configs/NB-097.md`.

### 1. Encoder time resolution — NB-097 (rejected 2026-11-13)

> **Result:** rejected. Against NB-084 on `test_held_4rep`, the selected
> epoch scores Top-100 −2 [−108, +92] and invNR −0.0083 [−0.0135, −0.0026];
> the epoch 30–89 average is no gain (Top-100 +12, invNR −0.0035). NB-098 is
> dropped. Details in `experiments/configs/NB-097.md`.


- **Observation:** the EEGNet in every run since NB-002 average-pools the
  120-sample window by 4 and then 8. Its final layer sees **3 time bins of
  about 267 ms** (`final_conv_length == 3`, checked by building the model).
  Its first temporal kernel is 64 samples, 533 ms.
- **Why it may matter:** the response to an image changes over tens of
  milliseconds, and the network cannot tell *when* inside a 267 ms bin a
  deflection occurred. LG-091 found predictions unchanged by ±17 ms input
  shifts, which fits a network that is nearly blind to timing.
- **Test:** `pool2_kernel_size=2`, giving 15 bins of about 67 ms
  (`scripts/run_nb097.py`). From random weights, paired with NB-084
  (LG-091B), because the pretrained final layer does not fit.
- **Confound:** the final layer grows from 1.26M to 5.98M parameters. NB-084
  showed width alone adds little on held-out images, so a clear gain would
  still point at time resolution.
- **If it clears:** shorter temporal kernels (`kernel_length=32`,
  `depthwise_kernel_length=8`), then redo Gifford pretraining with the new
  network.
- **Cost:** about 90 minutes training, 6 minutes evaluation.

### 2. Does held-out retrieval peak early? — HO-002 (done 2026-11-14: no)

> **Result:** no early peak. Epochs 10–30 are about 100 Top-100 hits below
> the epoch 30–89 average; epochs 60 and 90 tie with it. The schedule
> stays. Table in `experiments/configs/NB-097.md`.


- **Observation:** every run keeps 90 per-epoch candidates
  (`runs/<uid>/candidates/candidate-step=*.ckpt`). Training-image scores keep
  rising with schedule and learning rate; held-out scores do not.
- **Test:** evaluate NB-079 candidates at epochs 10, 20, 30, 45, 60 and 90
  and score `test_held_4rep`.
- **If held-out peaks before epoch 30:** shorten the schedule or average an
  earlier window of epochs. That is a free gain for the final model.
- **Cost:** six evaluations of about 6 minutes.

### 3. Raw-EEG ridge reference — D2 (done 2026-11-14)

> **Result:** the ridge is at the no-EEG floor (held-out invNR 0.588; a
> constant mean-target predictor gets 0.578; NB-084 0.732), so the network
> adds a lot. It also showed the 200 held-out test images sit near the mean
> target: their chance floor is about 0.578 invNR and 240 Top-100 hits, not
> 0.5 and 96. Paired results stand; prefer invNR. Details in
> `experiments/configs/NB-097.md`.


- **Test:** closed-form ridge from the normalized, masked single trial
  (32 × 96 values) to the DINOv2 target, fitted on the 16 training
  participants and scored on the same four participants.
  `scripts/reve_ridge.py` has the accumulation and scoring pattern.
- **Why:** a linear map cannot memorize 16,340 images the way a 1.26M
  parameter network can. If ridge is close to the network on held-out
  images, the network adds little beyond a linear read-out and the encoder is
  the place to work. If ridge is far below, the encoder already earns its
  keep and data or loss matter more.
- **Cost:** about an hour of coding, minutes to run.

### 4. Loss that does not depend on the training catalogue

- **Observation:** the loss is ClipLoss with unnormalized predictions, no
  temperature and in-batch negatives only (`norm_kind: y`,
  `temperature: false`, `symmetric: false` in the NeuralBench image config).
  It rewards telling training images apart.
- **Test:** add a direct regression term toward the true target (cosine or
  MSE) to the NB-079 recipe, one predeclared weight. Regression has no
  negatives, so nothing in it refers to other training images.
- **Also cheap:** dropout 0.5 instead of 0.25 on the NB-079 recipe. Note the
  package wrapper casts model kwargs to `int`; dropout is inactive at
  inference, so the package is unaffected, but the wrapper should be fixed
  before any non-integer kwarg matters.
- **Cost:** one run each; the regression term needs a small code change in
  `scripts/run_nb017.py`.

### 5. A different encoder family

- **Observation:** ATCNet, REVE and BENDR were rejected on 200-image cells
  with ±1.5 point noise, or at low exposure, before the large-gallery metric
  existed. No encoder other than EEGNet has been judged on a metric that can
  see a difference.
- **Candidates:** `SimpleConvTimeAgg` (`neuralbench/models/simpleconv_time_agg.yaml`:
  dilated convolutions with a learned time aggregation and a spatial merger
  over electrode positions) and a shallow spatio-temporal network such as
  braindecode's `ShallowFBCSPNet`.
- **Work needed:** `run_nb017.py` takes `--brain-model-name`, but
  `scripts/submission_eegnet_norm_mask.py` and
  `scripts/package_sealed_submission.py` are EEGNet-only. A new wrapper and a
  replay test are needed before any upload.
- **Do after direction 1:** if finer time bins help EEGNet, an encoder built
  around time is the natural next step. If they do not, this is lower value.

### 6. More distinct images for pretraining — NB-101 (rejected 2026-11-16)

> **2026-11-14:** chosen as the next direction after NB-097 and NB-100 were
> rejected. Prepared as NB-101 (THINGS-EEG1); plan, gates and commands in
> `experiments/configs/NB-101.md`.
>
> **2026-11-16 result:** rejected. Held-out invNR −0.0031 [−0.0055, −0.0005]
> and Top-100 −47 against the NB-079 average. THINGS-EEG1 shares 16,340 of
> its images with Xu2025 and added only 3,480 new ones (+21%), so this was a
> weak test of the idea; its single-presentation 10 Hz trials also made
> stage-A monitoring worse. Alljoined-1 (different image set) is untested.


- **Observation:** pretraining is the only lever since NB-083 that
  transferred to held-out images, and it added participants on the *same*
  images. The gap between training and held-out images says the number of
  distinct images (16,540) limits generalization to new ones.
- **Candidates:** THINGS-EEG1 (`neuralbench/tasks/eeg/image/datasets/grootswagers2022human.yaml`),
  which the organizers list as recommended; and Alljoined-1
  (`Xu2024Alljoined`, already on disk), which uses a different image set.
  How many images each adds beyond the 16,740 has not been counted here.
- **Checks first:** that all 32 Xu2025 electrodes exist by name; that every
  cell-5 held-out image is removed from the new data by image identity (as
  `prepare_nb079.py` does); download size and disk (76 GB free on
  2026-11-13).
- **Cost:** a day or more. Worth starting only if directions 1 to 4 are
  done or running.

### 7. Ensembles, re-judged — ENS-002 (done 2026-11-16: no clear)

> **2026-11-16 result:** `ensemble_predictions.py --per-window` now writes
> ensembles `lg_heldout.py` can score in 4-repeat groups. Of three ensembles
> fixed in advance, none clears: NB-079 + NB-101 ties (invNR −0.0001), adding
> NB-084 hurts (−0.0027), and all 11 models raise invNR (+0.0033 [+0.0013,
> +0.0055]) with Top-5 2 lower (35 vs 37). Record:
> `experiments/configs/ENS-002.md`.

- ENS-001 raised invNR but not Top-k on the old metric. Whether ensembles
  help on held-out images is untested. `scripts/ensemble_predictions.py`
  writes aggregated predictions, which `lg_heldout.py` cannot split into
  4-repeat groups; it needs a per-window ensemble mode first. Low cost, low
  to moderate value.

## Not recommended

- **More recipe tuning** (learning rate, batch size, averaging probability,
  schedule length beyond what HO-002 suggests): these move training-image
  scores.
- **Per-participant alignment at prediction time:** batches may mix
  participants and no state may persist across `predict` calls
  (`scientific_faq_image.md`).
- **Anything that uses the sealed gallery:** forbidden by the Terms.

## Calendar

The sealed phase ends 2026-11-21 (Anywhere on Earth), one upload per day,
best of the last five uploads counts. A final model takes about half a day
to train, package and replay. Leave 11-19 to 11-21 for that and for uploads.
