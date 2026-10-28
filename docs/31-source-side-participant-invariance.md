# Source-side participant invariance

## The problem this branch targets

The strict development protocol asks a model trained on EEG from 16 people to
retrieve images from EEG recorded from two different people. EEGNet can learn
image-related signal, but it can also learn patterns that identify the person
wearing the headset. Those person-specific patterns may not transfer to a new
participant.

## The proposed training-only signal

NB-040 keeps the promoted 24/120 timing mask, EEGNet, data order, and exact
second strict split fixed. It adds one small classifier beside the normal
image-retrieval loss.

1. EEGNet predicts the usual 1,536-number image embedding from an EEG window.
2. The small classifier tries to identify which of the 16 *training*
   participants produced that embedding.
3. A gradient-reversal layer makes EEGNet receive the opposite of that
   classifier's gradient. The classifier learns to recognize participants;
   EEGNet is gently encouraged to remove participant-identifying information
   from the embedding while still minimizing the ordinary image-retrieval loss.

The strength is deliberately mild (0.01) and is not presented as a known
optimum. It is a clean first test of one plausible source of poor
cross-participant transfer.

## What this does not do

This is not test-time subject alignment. The held-out validation participant
IDs never enter the adversarial loss, and the predictor receives only EEG at
validation and inference. It stores no batch-level or cross-call participant
state. The source classifier is a training aid and is not part of the eventual
EEG-to-image prediction contract.

## Why NB-040 is a smoke test rather than a quality screen

Regularization can make early learning slower. Earlier strict EEGNet evidence
showed that a short run can look weak even when a longer run learns. NB-040
therefore runs only three epochs to verify implementation facts:

- the 16 source classes and adversarial loss are active;
- a held-out participant cannot enter the training adversary;
- ordinary validation still completes without identity input; and
- the adversary is included in full-state checkpoint and safe-resume handling.

If those checks pass, the meaningful comparison is a fresh 30-epoch paired
run on the same manifest, followed by a separate validation-only full-gallery
retrieval evaluation. A favorable proxy alone will not promote the branch.

## Relationship to the timing-mask result

The timing mask is now fixed because its three paired full-gallery comparisons
all improved: +0.50, +2.25, and +1.25 percentage points. Holding it fixed lets
the next comparison isolate the subject-transfer factor instead of mixing two
new ideas.

Source records: [NB-038](../experiments/configs/NB-038.md),
[NB-039](../experiments/configs/NB-039.md), and
[NB-040](../experiments/configs/NB-040.md).
