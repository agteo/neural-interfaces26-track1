# A practical primer on model training and learning rates

This guide explains the concepts behind our EEG-to-image experiments in plain language. It is a learning note, not a clinical EEG guide.

## What the model is learning

Each example pairs a short EEG response with the image a participant viewed. The model receives EEG and predicts the image's DINOv2 numerical embedding. It is not generating a picture directly; it is trying to place an EEG-derived prediction near the correct image representation.

## Two meanings of “epoch”

| Term | Meaning in our work |
|---|---|
| EEG epoch/window | A short segment around an image event; our EEGNet runs use a one-second window. |
| Training epoch | One training cycle using a configured amount of EEG windows. |

A training epoch contains many EEG windows. For Xu2025Alljoined, `max_neuro_hours_per_epoch` caps the amount of windowed EEG shown in one training epoch. With one-second windows, one window-hour is roughly 3,600 examples and ten window-hours is roughly 36,000 examples.

NB-009 and NB-013 use 40 training epochs at ten window-hours each: about 1.44 million example presentations. This makes them much more substantial tests than the earlier one-window-hour baseline series.

## Batch, loss, and gradient descent

Our usual batch size is 64. For every batch:

1. The model predicts an image embedding from each EEG window.
2. A loss measures the difference from the correct image embedding.
3. Backpropagation calculates how every model weight contributed to the loss.
4. Gradient descent adjusts those weights slightly to reduce future loss.

We use AdamW, a common adaptive gradient-descent optimizer. It uses both the current error signal and a running history of prior updates.

## Weights versus hyperparameters

| Item | Meaning | Source |
|---|---|---|
| Model weights | What the model has learned from the data. | Learned during training. |
| Optimizer state | AdamW's running update history, similar to momentum. | Built during one run. |
| Learning rate | Size of each weight adjustment. | Chosen before a run. |
| Learning-rate schedule | Rule for changing the learning rate during a run. | Chosen before a run. |
| Epoch, batch size, exposure | Rules about the amount and grouping of data. | Chosen before a run. |

Everything except the learned weights is a training rule, usually called a hyperparameter.

## Learning-rate intuition

Imagine model weights as a location on a landscape where lower ground means lower loss.

- A large learning rate takes large steps. It is useful early when the model is far from a useful solution, but can overshoot or become unstable when too large.
- A small learning rate takes careful steps. It is useful for refinement or when starting from already-good weights, but can make learning nearly stop when too small.

A common schedule is:

```text
early: explore with larger steps
late: refine with smaller steps
```

NB-009's schedule intentionally reached near zero at the end of its 40 planned epochs. It was configured to stop making meaningful changes at that point.

## Checkpoints, resume, and continuation

A full checkpoint contains:

```text
learned model weights
optimizer state
learning-rate schedule position
trainer state: completed epoch, update count, callbacks
```

A resume restores all of it after an interruption. NB-012 safely resumed at epoch 28 and repeated only incomplete work.

A continuation experiment is different: it loads good learned weights, but starts a new optimizer state, new nonzero learning rate, new schedule, and a predeclared additional budget. This lets the model make new meaningful adjustments after a prior schedule has decayed to near zero.

## Training, validation, and test data

- Training updates model weights.
- Validation chooses checkpoints and training settings.
- Test estimates final performance after choices are locked.

Training loss alone is insufficient: a model can memorize quirks of its training examples. We select by validation rank and test only once after training. Repeatedly changing a model because of an observed test score makes that test less independent.

Our current public split shares participants and images between partitions. It is useful for controlled comparisons, but not a final measure of transfer to unseen people and unseen images.

## Why we use 40 epochs

Forty epochs are a NeuralBench preset and a controlled comparison budget, not a contest-mandated training cap. The consequential exposure setting has been one versus ten window-hours per epoch. NB-009 showed that one window-hour left EEGNet underexposed.

## How AI labs use the same ideas

The scale differs, but the broad pattern is the same:

```text
random initialization
→ large-scale pretraining
→ learning-rate decay
→ retained checkpoint
→ task-specific fine-tuning with a new schedule
→ validation and evaluation
```

Large labs use far more data, GPUs, and distributed systems, but still make the same core choices: data exposure, learning rate, schedules, checkpoint selection, and safeguards against mistaking a lucky evaluation for a real improvement.

## How this maps to our current decision

NB-009's high-exposure EEGNet result is promising but comes from model seed 33. NB-013 repeats the same protocol with model seed 34 and the same data split. If it remains substantially above the old low-exposure range, the exposure finding is more credible. A seed-35 replication would then measure the three-seed stability.
