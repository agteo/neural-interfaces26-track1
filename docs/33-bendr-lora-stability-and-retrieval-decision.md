# BENDR LoRA: what NB-046 to NB-049 establish

## The question

The EEGNet strict-transfer baseline has reached 7.00% full-gallery Top-5 on
the second participant-and-image holdout split. BENDR is a substantially
different, pretrained EEG representation. The BENDR branch asks whether a
pretrained encoder, adapted carefully to this task, can beat that baseline.

## What the completed runs show

| Experiment | What it tested | What we learned |
|---|---|---|
| NB-046 | BENDR compatibility | BENDR weights, its 256 Hz/256-sample input, and a 32→19 learned channel adapter run on this machine. This was a one-batch technical check, not a score. |
| NB-047 | LoRA adaptation at `5e-4` | The first adaptation schedule diverged: losses became non-finite from epoch 2. Its retained epoch-0 checkpoint is not a valid quality candidate. |
| NB-048 | Same adaptation at `1e-5` | The lower optimizer and OneCycle maximum learning rates completed all 30 epochs with finite training and validation values. The selected proxy checkpoint is epoch 27. |
| NB-049 | Full-gallery validation | It reached 2.75% subject-aggregated Top-5, below the paired 7.00% masked EEGNet baseline. It did no training and never accessed the reserved test loader. |

## The important distinction

NB-048's 0.5071 is a *batch-rank proxy* used to choose a checkpoint during
training. It is not an image-retrieval percentage and cannot be compared
directly with EEGNet's 7.00% Top-5.

NB-049 instead asks every held-out validation EEG window to retrieve its image
from the complete 200-image gallery, then averages Top-5 accuracy by held-out
participant. This is the comparable quality metric.

## What remains a limitation

BENDR's pretrained montage expects 19 channels. Our data have 32 channels;
the adapter directly maps only 10 of BENDR's target channels at initialization.
The other nine channel mappings have to be learned. Therefore a poor NB-049
result would reject this *specific BENDR plus adapter plus LoRA recipe*, not
pretrained EEG encoders in general.

## Decision

NB-049's 2.75% result rejects this BENDR recipe as a quality alternative to
the masked EEGNet baseline. Keep the implementation lesson—large BENDR LoRA
adaptation required the lower `1e-5` schedule to remain finite—but do not run
the planned cross-split replication. This is not evidence that every
pretrained EEG model is ineffective.

The next operational branch is separate: reproduce the high-exposure EEGNet
idea on the 63-channel Gifford2022Large contract, which is compatible with the
current submission interface. Neither branch uses reserved test participants
or images from the strict Xu2025 protocol.
