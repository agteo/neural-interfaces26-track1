# 04 — Research roadmap and reading list

This note maps research ideas to controlled Track 1 experiments. It prioritizes
changes that match the sealed task: new participants, new images, 32-channel
Emotiv EEG, fixed one-second inputs, and a required 1,536-dimensional DINOv2
output.

## The most important constraint

Many THINGS-EEG2 papers report within-subject results, use a known 200-image
gallery, average dozens of repetitions before decoding, or adapt using the test
subject/gallery. Those studies are scientifically useful, but their headline
scores are not directly comparable with the competition.

For sealed evaluation, prefer ideas that:

- learn from multiple source participants;
- do not need the hidden participant's identity or labels;
- work on one independently presented epoch;
- do not retain state across prediction calls;
- return a DINOv2-giant embedding without seeing the hidden gallery; and
- improve `test/full_retrieval/top5_acc_subject-agg` on a subject-held-out
  public proxy across several seeds.

## Recommended experiment order

### 1. Establish the matched Alljoined-1.6M baseline

Before optimizing THINGS-EEG2, run unchanged EEGNet on `Xu2025Alljoined` with
seeds 33, 34, and 35. This dataset uses the same 32-channel Emotiv montage and
natural-image protocol as the sealed cohort. Its paper reports approximately
log-linear decoding improvement as data volume grows, making dataset scale a
serious variable rather than mere setup detail.

Variables to record:

- number of participants and trials used;
- participant-held-out versus random timeline split;
- mean and spread across seeds;
- training time and peak memory;
- full-retrieval subject-aggregated Top-5 and inverse normalized rank.

### 2. Fix evaluation before tuning models

Create a public proxy that holds out entire participants as well as images.
Random window or timeline splits can reward participant-specific structure and
overstate sealed transfer. Use the same split for every subsequent ablation.

High-value diagnostic variables:

- per-subject score and variance;
- gallery size and chance Top-5 (`5 / N`);
- performance with one repetition versus scorer-side repetition averaging;
- subject identity predictability from learned embeddings;
- hubness: how often a few gallery items dominate nearest-neighbor results.

### 3. Tune the learning objective before building a large model

The current baseline uses an asymmetric CLIP-style loss without a learned
temperature. Controlled candidates are:

1. learned versus fixed contrastive temperature;
2. symmetric EEG-to-image plus image-to-EEG loss;
3. multi-positive contrastive loss for repeated presentations of one image;
4. normalized MSE or cosine regression combined with contrastive loss;
5. subject-balanced batches and hard negatives from semantically similar
   images;
6. batch size, coupled with learning-rate scaling.

Change one objective component at a time. A larger batch changes the number of
contrastive negatives, so it is not merely a speed setting.

### 4. Test robust EEG augmentations

These are relatively cheap and directly target noise and hardware shift:

- channel dropout or masking;
- short temporal masking;
- small temporal shifts around image onset;
- mild amplitude scaling and additive noise;
- frequency-band dropout;
- channel-coordinate jitter only if physically defensible;
- repetition consistency: different trials of the same image should produce
  nearby embeddings.

Start with channel dropout because the sealed setting changes participants and
electrode measurements. Avoid augmentations that leak validation/test examples
or destroy the early visual evoked response.

### 5. Ablate temporal and spectral information

The competition always supplies `-0.2` to `+0.8` seconds at 120 Hz, but the
model can mask or emphasize subwindows internally. Candidate comparisons:

- `0–0.2`, `0–0.4`, `0–0.6`, and the complete post-stimulus interval;
- with and without the pre-stimulus baseline samples as model input;
- early versus late temporal branches;
- broadband versus delta/theta/alpha/beta-informed branches;
- alternative internal normalization or re-referencing.

NICE and ATM both motivate temporal, spatial, and spectral ablations. Do not
alter only the evaluation input preprocessing: training and submission must see
the same transformation.

### 6. Compare encoders

Recommended progression:

1. tuned EEGNet;
2. frozen REVE encoder plus a small ridge/MLP projection head;
3. partially fine-tuned REVE if memory permits;
4. a compact subject-unified spatio-temporal encoder inspired by NICE/ATM or
   ENIGMA;
5. an ensemble only after two models show complementary errors.

REVE is attractive because its channel-name/position representation was built
for heterogeneous electrode arrangements. ENIGMA is especially relevant
because it was developed by Alljoined authors and evaluates both THINGS-EEG2
and Alljoined-1.6M. However, subject-specific latent layers or calibration must
be redesigned for an unseen-subject, stateless submission contract.

### 7. Improve the visual target carefully

The submitted output must remain a DINOv2-giant vector, but auxiliary training
targets can be explored:

- different DINOv2 layers or layer mixtures;
- global token versus patch-token summaries;
- semantic CLIP targets as an auxiliary head;
- category/caption auxiliary losses using training metadata only;
- multiple visual teachers with late score/embedding fusion;
- target whitening or dimensional bottlenecks fitted only on training data.

Recent work suggests that patch-level and multiple-teacher targets can add
information, but any test-time method requiring the hidden candidate gallery is
not directly compatible with the competition wrapper.

### 8. Multi-dataset pretraining and matched fine-tuning

Pretrain a channel-aware encoder on permitted public datasets, then fine-tune
on Alljoined-1.6M. Possible sources include Alljoined-1, Alljoined-1.6M,
THINGS-EEG1, and THINGS-EEG2. Handle different montages through channel names
and coordinates rather than zero-padding into one arbitrary fixed layout.

Compare:

- Alljoined-only training;
- THINGS pretraining followed by Alljoined fine-tuning;
- mixed-dataset training with balanced dataset sampling;
- frozen versus fine-tuned shared encoder.

Document licences and prevent image or participant overlap from contaminating
the held-out evaluation.

## Suggested first controlled experiments after NB-004

Progress: the unchanged Alljoined-1.6M EEGNet runs for seeds 33, 34, and 35 are
complete as NB-002, NB-003, and NB-005. The three-seed baseline mean is 2.7917%
subject-aggregated Top-5. The next experiment is intentionally undecided while
evaluation design and model-comparison priorities are reviewed.

| Priority | Change | Why |
|---:|---|---|
| 1 | Unchanged EEGNet on Alljoined-1.6M, seed 33 | Establish the closest public sealed proxy |
| 2 | Repeat seeds 34 and 35 | Measure noise before interpreting small gains |
| 3 | Participant-held-out evaluation | Optimize for the actual generalization problem |
| 4 | Frozen REVE probe | Strong, organizer-supported channel-aware baseline |
| 5 | Learned temperature | Small objective change with a clear causal interpretation |
| 6 | Symmetric contrastive loss | Tests whether bidirectional alignment helps |
| 7 | Channel dropout | Targets electrode/participant robustness cheaply |
| 8 | Multi-positive repetition loss | Uses repeated-image structure during training |
| 9 | Compact ENIGMA-like encoder | Tests a task-specific subject-unified architecture |
| 10 | Multi-dataset pretraining | Higher cost; worthwhile only after evaluation is stable |

## Core reading list

### Competition and organizer material

1. [Track 1 Scientific FAQ](https://github.com/neural-interfaces26/2026-competition/blob/main/codabench/pages/scientific_faq_image.md) — read first for the real sealed contract, preprocessing, batching, gallery, and subject-image aggregation.
2. [Track 1 executable scorer](https://github.com/neural-interfaces26/2026-competition/blob/main/tracks/image_decoding/objective.py) — the most authoritative definition of what a prediction must return and how it is ranked.
3. [Alljoined1 — A dataset for EEG-to-Image decoding](https://arxiv.org/abs/2404.05553) — the original 64-channel, eight-participant dataset and data-quality motivation.
4. [Alljoined-1.6M: A Million-Trial EEG-Image Dataset](https://arxiv.org/abs/2508.18571) — the closest public match to sealed hardware; focus on scale, lower-cost hardware, and data-volume ablations.
5. [ENIGMA: EEG-to-Image in 15 Minutes Using Less Than 1% of the Parameters](https://arxiv.org/abs/2602.10361) — by Alljoined authors; focus on the subject-unified backbone, latent alignment, and THINGS/Alljoined ablations.

### Dataset and baseline foundations

6. [A large and rich EEG dataset for modeling human visual object recognition](https://doi.org/10.1016/j.neuroimage.2022.119754) — the THINGS-EEG2 acquisition and experimental design paper.
7. [EEGNet: A Compact Convolutional Network for EEG-based BCIs](https://arxiv.org/abs/1611.08024) — understand the inductive biases of the current baseline before tuning it.
8. [REVE: A Foundation Model for EEG](https://arxiv.org/abs/2510.21585) — heterogeneous montage handling, 4D positions, masked pretraining, and frozen/fine-tuned transfer.

### Task-specific methods

9. [NICE: Decoding Natural Images from EEG for Object Recognition](https://arxiv.org/abs/2308.13234) — contrastive EEG/image alignment plus temporal, spatial, spectral, and semantic analyses.
10. [ATM: Visual Decoding and Reconstruction via EEG Embeddings with Guided Diffusion](https://arxiv.org/abs/2403.07721) — read the encoder and time/brain-region ablations; image generation is secondary for this retrieval competition.
11. [SATTC: Structure-Aware Label-Free Test-Time Calibration](https://arxiv.org/abs/2603.20738) — valuable analysis of cross-subject shift and retrieval hubness. Its gallery-dependent calibration is mainly diagnostic here because the sealed model does not receive the hidden gallery.
12. [SCORE: Subject Coordinate Recovery](https://arxiv.org/abs/2608.19134) — directly evaluates THINGS-EEG2 and Alljoined-1.6M cross-subject retrieval. Treat its deployment adaptation cautiously against the stateless competition contract.

## How to read reported numbers

Before comparing any paper score with ours, write down:

- within-subject or unseen-subject evaluation;
- single trial or averaged repetitions;
- number and identity of gallery candidates;
- whether test images/categories were seen during training;
- whether the method uses test-subject data, subject IDs, or the test gallery;
- output visual embedding and similarity function;
- split unit: windows, sessions, images, or participants.

If any of these differ, the score answers a different question. Borrow the
mechanism, not the headline percentage.
