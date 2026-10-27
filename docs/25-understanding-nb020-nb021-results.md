# Understanding NB-020 and NB-021: a strict-holdout seed replication

## What changed

NB-020 repeated NB-018's 30-epoch EEGNet training using the exact same split
manifest, but a different model initialization seed: 34 instead of 33. The
launcher checked the manifest before training, so participants, image galleries,
training budget, and data seed stayed fixed.

NB-021 then evaluated NB-020's selected checkpoint without training. It used
only the validation loader: two participants unseen during training and their
disjoint 200-image gallery. The reserved test loader was never passed to the
evaluator.

## Results

NB-020's batch validation rank rose from 0.494846 before training to a best of
0.552763 at zero-based epoch 27. NB-018 seed 33 reached 0.562166 under the
same protocol, so seed 34 was slightly lower but remained clearly above the
random-like 0.5 rank region.

The comparable full-gallery retrieval results are:

| Model seed | Experiment | Subject-aggregated Top-5 | 200-image random Top-5 |
|---:|---|---:|---:|
| 33 | NB-019 | 5.7500% | 2.5000% |
| 34 | NB-021 | 5.5000% | 2.5000% |

The two-seed mean is **5.6250%** and the sample standard deviation is **0.1768
percentage points**. The 0.25 percentage-point difference is small enough to
support a stable strict-holdout signal, but two seeds on one validation split
are not sufficient to promote a final transfer model.

## Next step

NB-022 repeats the same 30-epoch training with model seed 35 and the exact
same manifest. If its validation trajectory is viable, it will receive its own
validation-only full-gallery retrieval pass. Only then will we summarize the
three-seed strict-holdout baseline and choose the next modeling change.
