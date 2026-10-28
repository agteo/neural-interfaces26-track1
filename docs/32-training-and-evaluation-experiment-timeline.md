# Training and evaluation experiment timeline

This guide explains the two kinds of experiment we use in the strict
participant-and-image-held-out protocol, and how the most recent experiments
fit together.

## The short version

| Type | What it does | Changes model weights? | Main output |
|---|---|---:|---|
| Training experiment | Starts from a specified initialization, repeatedly shows training EEG windows, and updates the neural-network weights. | Yes | A selected checkpoint plus learning curves and a batch-validation proxy. |
| Validation-only retrieval experiment | Loads an existing, frozen checkpoint and measures it against the complete held-out validation gallery. | No | Strict subject-aggregated full-gallery Top-5 accuracy. |
| Ensemble evaluation | Loads two or more existing frozen checkpoints, combines their predictions by a predeclared rule, and measures retrieval. | No | Ensemble Top-5 accuracy. |

The full-gallery metric is our decision metric. The training-time batch metric
is useful for selecting a checkpoint, but it is not a substitute for asking
whether the true image appears in the top five among all 200 held-out images.

## What stays protected

The strict second split used by the recent series has:

- 16 training participants and training images;
- two validation participants (`Xu2025Alljoined/10` and `/8`) and a separate
  200-image validation gallery; and
- two reserved test participants and a separate 200-image test gallery.

Every evaluation below passes only the validation loader. NeuralBench labels
the internal Lightning loop as `test` because that is how it attaches its
retrieval callback, but no reserved test examples are passed to it.

## Timeline of the active masked EEGNet series

| Experiments | Type | What happened | Result / role |
|---|---|---|---|
| NB-032 | Training | Trained a masked EEGNet on strict split seed 34 from model seed 33. The fixed 24/120 pre-stimulus mask was active in training and validation. | Produced a retained selected checkpoint. |
| NB-033 | Validation-only retrieval | Loaded NB-032's selected checkpoint and measured the 200-image validation gallery. | 7.0% subject-aggregated Top-5. |
| NB-038 | Training | Repeated the same masked EEGNet protocol on the exact same strict split, changing only model initialization to seed 34. | Produced a second retained selected checkpoint. |
| NB-039 | Validation-only retrieval | Loaded NB-038's selected checkpoint on the same 200-image validation gallery. | 7.0% Top-5. This is the active single-model comparison baseline. |
| NB-040 | Training mechanics smoke | Added a source-participant adversary for three epochs to prove that the training-only mechanism and safe resume worked. | Mechanics passed; not a quality result. |
| NB-041 | Training | Ran the source-participant adversary for the full 30-epoch budget. | Produced a selected checkpoint. |
| NB-042 | Validation-only retrieval | Loaded NB-041's selected checkpoint. | 6.0% Top-5; rejected the tested adversary recipe. |
| NB-043 | Training | Trained a fresh EEGNet with multi-positive InfoNCE in place of the stock single-positive CLIP loss. | Produced a selected checkpoint. |
| NB-044 | Validation-only retrieval | Loaded NB-043's selected checkpoint. | 5.0% Top-5; rejected the tested objective recipe. |
| NB-045 | Ensemble evaluation | Loaded NB-032 and NB-038, L2-normalized each embedding, averaged them equally, then L2-normalized the average. | 6.5% Top-5; below either individual 7.0% model, so this equal-weight ensemble does not help. |

## Why a training run is followed by an evaluation run

A training run has many checkpoints, one after each epoch. We select one using
the same held-out batch-validation rank proxy throughout the series. That
prevents the full-gallery result from silently steering training decisions.

After the training run is complete, a separate evaluation experiment loads the
one selected checkpoint and performs full retrieval over the 200-image gallery.
It answers a clean question: *does this exact trained model retrieve the right
image more often than the comparison model?*

For example, NB-043 trained a different objective. NB-044 did not improve or
modify it; it simply measured the finished model. The 5.0% result means that
the specific training change did not improve the strict retrieval task.

## Why NB-045 is different

NB-045 does not create a third model. It combines two already-trained masked
EEGNets that were trained independently from different random starts. Its rule
was fixed in advance: normalize each model's 1,536-number predicted image
embedding, average the two vectors, and normalize once more.

Because the equal-weight ensemble reached 6.5%, it does not justify an
ensemble-weight search on this validation split. The useful lesson is that
these two models' errors were not complementary enough for this simple
combination to beat the individual 7.0% checkpoints.

## Practical reading rule

When you see an experiment ID, ask these two questions:

1. **Did it train?** If it has epochs, optimizer updates, training time, a
   `last.ckpt`, and candidate snapshots, it trained new weights.
2. **What checkpoint did it evaluate?** If its training budget is `none` and
   it names a source checkpoint, it only measured an already-trained model.

This separation lets us test model ideas while keeping the held-out gallery as
an honest decision measurement.
