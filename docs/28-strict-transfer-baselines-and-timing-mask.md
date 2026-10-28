# Strict-transfer baselines and why NB-033 is promising

This document separates the strict EEGNet evidence from the later ATCNet
architecture branch. It covers NB-026 through NB-033 only.

## 1. What every score here measures

Each strict development split keeps people and images apart:

- 16 participants and 16,340 images train the model;
- two different participants and a separate 200-image gallery validate it;
- two further participants and a further 200-image gallery remain reserved.

The reserved test loader was not passed to these evaluators. With a 200-image
validation gallery, random Top-5 accuracy is 2.5%.

This is harder and more relevant than the earlier shared-participant setup:
the model must connect EEG from people it has not trained on to images it has
not trained on.

## 2. A second split checks whether the first one was unusually favorable

The first strict split (split seed 33) produced the frozen EEGNet three-seed
baseline of 5.75%, 5.50%, and 6.25% Top-5, for a 5.83% mean.

NB-026/027 moved to a new, predeclared participant/image split (split seed 34)
while retaining model seed 33. It scored 4.75%. NB-028/029 then changed only
the model initialization to seed 34 on that same manifest and scored 5.75%.
The second split's two-seed mean is 5.25%.

The two split means are close enough to support the conclusion that strict
EEGNet learns signal above the 2.5% chance reference. They are not enough to
claim that one split is inherently easier or harder; the validation groups and
seed samples are small.

## 3. The timing question was tested without changing the input shape

The normal input spans -0.2 to +0.8 seconds around image onset: 120 samples in
total. The timing experiment did not shorten that epoch or alter preprocessing.
Instead, after the existing filtering, scaling, and baseline handling, it set
the first 24 samples (-0.2 to 0.0 seconds) to zero on every training and
evaluation pass.

This isolates a practical question: does pre-image signal make it harder to
generalize to unseen people and images? It is not a claim that pre-image EEG is
universally bad data.

## 4. Why NB-033 is promising

The masked and unmasked models can be compared within each split because each
pair uses the same participant/image manifest and model/data seed.

| Development split | Unmasked result | Masked result | Change |
|---|---:|---:|---:|
| Split seed 33: NB-019 vs NB-031 | 5.75% | 6.25% | +0.50 points |
| Split seed 34: NB-027 vs NB-033 | 4.75% | 7.00% | +2.25 points |

NB-033 matters because it repeats the *direction* of the first result on a
new participant/image partition: the fixed 24-sample mask improved Top-5 in
both comparisons. Its 7.00% score is also the strongest strict full-gallery
validation result so far.

That is useful evidence, but not a final model claim. Both masked runs use
model seed 33, and a 200-image, two-person validation set is noisy. The
correct interpretation is: retain this exact mask as a promising controlled
component, but do not spend many experiments searching minor mask variations.
It should be tested again only when a stronger candidate makes that
replication worthwhile.

## 5. Checkpoint evidence is physical, not just a label

NB-032 resumed safely after an interruption. Its callback-selected epoch label
did not exactly match the checkpoint's serialized step, so NB-033 evaluated
the exact retained checkpoint by SHA-256 rather than assuming the label named
the weights. The validation-only evaluator's provenance confirms it received
only `loaders['val']`; Lightning's internal `test` display label did not mean
the reserved test loader was used.

Future strict runs retain full-state `last.ckpt` files and pair each candidate
checkpoint with its completed validation metric. This keeps resumption and
selection auditable.

## What comes next

The timing-mask component is now frozen as an investigated constant while the
separate ATCNet branch tests a deliberately stronger short-window
representation. That architecture branch will receive its own joint summary
after NB-035, so its technical configuration work is not confused with the
evidence above.

Source records: [NB-026](../experiments/configs/NB-026.md),
[NB-027](../experiments/configs/NB-027.md),
[NB-028](../experiments/configs/NB-028.md),
[NB-029](../experiments/configs/NB-029.md),
[NB-030](../experiments/configs/NB-030.md),
[NB-031](../experiments/configs/NB-031.md),
[NB-032](../experiments/configs/NB-032.md), and
[NB-033](../experiments/configs/NB-033.md).
