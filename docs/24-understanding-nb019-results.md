# Understanding NB-019: full-gallery validation retrieval on the strict holdout

## What NB-019 measured

NB-019 did not train a new model. It loaded the validation-selected EEGNet
checkpoint from NB-018 and asked a harder question than the mini-batch metric:
can it retrieve the viewed image from all 200 held-out validation images?

The evaluator received only the validation loader: two participants never seen
in training and their disjoint 200-image gallery. The two reserved test
participants and their 200 images were not loaded or evaluated.

## Result

The primary result was **5.7500% subject-aggregated Top-5 accuracy**. The
same artifact reports subject-aggregated Top-1 accuracy of **1.7500%** and
inverse normalized mean rank of **0.6092964**.

For a 200-image gallery, random Top-5 selection would be 5 / 200 = **2.5%**.
The result is therefore 2.3 times that random reference. This is a meaningful
encouraging signal on the strict public holdout, but it is not a final model
claim: it comes from one trained model seed and one two-participant validation
partition.

## Why NB-020 is next

NB-020 repeats NB-018's 30-epoch EEGNet training with **model seed 34**. Its
data/split seed stays 33, and the launcher verifies that the generated split
manifest exactly matches NB-018's persisted manifest. Thus the only intended
scientific change is the model's random initialization and training-order
trajectory.

If the new run learns comparably, it will receive its own validation-only,
full-gallery retrieval evaluation. The reserved test partition remains unused
while we establish whether this finding is stable.

## Checkpoint and artifact provenance

NB-019 used NB-018's zero-based epoch-28 (human-facing epoch-29) checkpoint
at step 16,327, with SHA-256
`4fd80df477d2d268bebd6325135f06eb5565057410458bd14d560abf37a03e38`.

The completed external evaluation artifact is:

`C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-019\20261027T084601164873Z`

Its `status.json` records the metrics, source checkpoint, source manifest, and
the loader policy that excludes the reserved test loader.
