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

## Next controlled test: NB-030

NB-030 tests one input-alignment hypothesis. The official model input is a
one-second, 120-sample epoch spanning -0.2 to +0.8 seconds around image onset.
Instead of shortening that input, it preserves all 120 samples and the existing
baseline correction, filtering, scaling, and clipping. After preprocessing,
the first 24 samples (-0.2 to 0.0 seconds) are set to zero in every training,
validation, and retrieval forward pass.

This asks one precise question: does pre-image EEG signal harm generalization?
It is not a claim that the pre-stimulus segment is invalid, and it does not
change model capacity, input dimensions, optimization, exposure, participants,
or image galleries.

NB-030 uses split seed 33 and model seed 33, making NB-018/NB-019 its paired
baseline. It runs the full 30 epochs rather than a compressed short gate,
because strict EEGNet learning improved materially after epoch five in earlier
work. A selected checkpoint will receive the same separate full-gallery
validation retrieval evaluation only if its training run completes. A promising
result needs replication on the second strict split before promotion.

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
