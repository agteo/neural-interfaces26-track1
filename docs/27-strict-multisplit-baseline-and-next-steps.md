# Strict multi-split EEGNet baseline

## What has now been established

The public Xu2025Alljoined development data has been evaluated with a stricter
protocol than the original shared-participant runs. Each strict split holds out
both participants and image galleries, uses 16 training participants, two
validation participants, two reserved-test participants, and separate
16,340 / 200 / 200 image galleries. The reserved-test loaders have not been
used for model selection.

| Development split | Model seeds | Full-gallery validation Top-5 | Mean |
|---|---|---:|---:|
| Split seed 33 | 33, 34, 35 | 5.75%, 5.50%, 6.25% | 5.83% |
| Split seed 34 | 33, 34 | 4.75%, 5.75% | 5.25% |

Every result uses a 200-image validation gallery, so random Top-5 accuracy is
2.5%. The result range is evidence that the high-exposure EEGNet recipe learns
transferable signal, but it is not a sealed-score estimate: public development
participants and the sealed cohort differ.

## NB-028 and NB-029

NB-028 repeated the second split with only the model initialization changed
from seed 33 to seed 34. Its split manifest exactly matched NB-026, and it
completed 30 epochs / 16,890 updates. The validation-selected terminal
checkpoint had batch inverse normalized rank 0.5651527, compared with NB-026's
0.5623308.

NB-029 ran the separate, validation-only full-gallery evaluator on that
checkpoint. It reached 5.75% subject-aggregated Top-5, 1.25% Top-1, and
0.6168468 subject-aggregated inverse normalized mean rank. The evaluator passed
only `loaders['val']`; its internal Lightning test-loop labels do not indicate
that the reserved test loader was used.

## Pre-stimulus ablation: NB-030 and NB-031

NB-030 tested one input-alignment hypothesis. The official model input is a
one-second, 120-sample epoch spanning -0.2 to +0.8 seconds around image onset.
Instead of shortening that input, it preserves all 120 samples and the existing
baseline correction, filtering, scaling, and clipping. After preprocessing,
the first 24 samples (-0.2 to 0.0 seconds) are set to zero in every training,
validation, and retrieval forward pass.

This asks one precise question: does pre-image EEG signal harm generalization?
It is not a claim that the pre-stimulus segment is invalid, and it does not
change model capacity, input dimensions, optimization, exposure, participants,
or image galleries.

NB-030 used split seed 33 and model seed 33, making NB-018/NB-019 its paired
baseline. It completed all 30 epochs and selected a batch inverse normalized
rank of 0.5681418, versus 0.5621660 for NB-018. NB-031 then evaluated NB-030's
exact selected checkpoint on the same validation-only 200-image gallery. It
reached 6.25% subject-aggregated Top-5, versus NB-019's 5.75%: an absolute
gain of 0.50 percentage points on the paired first strict split.

This is promising but not yet a promoted model change. One seed and one
participant/image split cannot distinguish a repeatable gain from ordinary
split or seed variation. NB-032 is the predeclared replication: it keeps the
same 24-sample mask and model seed 33, but uses the second strict split already
defined by NB-026/NB-027. The decision will use its same validation-only,
full-gallery result; reserved test partitions remain untouched.

## Checkpoint provenance improvement

The historical strict runs exposed a bookkeeping limitation in NeuralBench's
default checkpoint naming: the serialized checkpoint epoch/step can lag the
validation event whose monitored score selected the file. This does not change
the NB-019/NB-031 retrieval measurements, which evaluated the exact files
recorded in their provenance, but it makes epoch labels alone unsafe evidence
of selection.

Starting with NB-032, the strict runner uses unique checkpoint filenames,
makes an immutable `selected.ckpt` copy of the callback-selected file, and
writes `selected-checkpoint-provenance.json`. That record reconciles the
callback score, checkpoint state, matching validation event, and SHA-256 hash.

## Higher-upside branch after this ablation

The next major research branch should combine a stronger learned EEG
representation with source-side, subject-invariant training. Cross-subject
alignment is a compelling hypothesis, but any submission implementation must
obey the Track 1 inference contract: examples are independent, shuffled,
batches can mix participants, and a model may not retain state across calls.
Thus a method requiring an accumulated collection of known same-subject target
epochs or direct access to the hidden candidate gallery cannot be copied into a
submission unchanged.

Use strict full-gallery milestones to manage that branch:

- 10% Top-5: clear improvement over the frozen strict EEGNet baseline;
- 20% Top-5: replicate on both development splits before investing further;
- 30% Top-5: prioritize submission-compatible packaging and deeper robustness
  work.

These are practical decision milestones, not forecasts or competition
thresholds. Keep the reserved public test partitions untouched until a
predeclared final evaluation.
