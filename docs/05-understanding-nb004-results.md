# 05 — Understanding the NB-004 results

NB-004 is the first real 63-channel EEG-to-image model in this project that was
trained, evaluated, packaged, reloaded, and replayed through the official Track
1 objective. This note explains what its numbers mean and what we should do
next.

## What was trained

NB-004 used:

- public `Gifford2022Large` / THINGS-EEG2 data;
- 10 participants and 63 EEG channels;
- EEGNet with 77,376 trainable parameters;
- seed 33;
- 1-second epochs from 200 ms before to 800 ms after image onset;
- signals resampled to 120 Hz;
- DINOv2-Giant image embeddings with 1,536 dimensions;
- a CLIP-style contrastive loss;
- one sampled EEG-hour per epoch;
- all 40 permitted epochs.

The best validation checkpoint came from epoch 39, the final epoch. Training
took 5,372.94 seconds, or approximately 89.5 minutes, excluding much of the
earlier dataset and embedding preparation.

## The final metrics

| Metric | Result | Simple random reference |
|---|---:|---:|
| Pooled full-retrieval Top-5 | 2.7465% | 2.5% |
| Subject-aggregated full-retrieval Top-5 | 3.5000% | 2.5% |
| Pooled Top-1 | 0.5880% | 0.5% |
| Subject-aggregated Top-1 | 0.7000% | 0.5% |
| Subject-aggregated mean inverse normalized rank | 0.5332 | approximately 0.5 |

There were 200 unique candidate images, so the simple random references are:

```text
Top-5 chance = 5 / 200 = 2.5%
Top-1 chance = 1 / 200 = 0.5%
```

NB-004 is above these references, but only modestly. It contains some useful
retrieval signal; it is not yet a strong decoder.

## Why there are two Top-5 values

The pooled result scores every evaluation epoch individually:

```text
top5_acc = 2.7465%
```

The subject-aggregated result first averages repeated predictions for the same
participant and image:

```text
top5_acc_subject-agg = 3.5000%
```

Averaging repetitions reduces EEG noise, which explains why the aggregated
score is higher.

The current public warm-up ranks individual epochs, so the pooled 2.7465% is
the closer estimate of the expected warm-up score. The private sealed phase
uses participant-image repetition averaging, making the 3.5% aggregation
protocol structurally closer to its scorer. Warm-up and sealed data still
differ in participants, montage, hardware, and images, so neither number
predicts the sealed score directly.

## What inverse normalized rank adds

Top-5 is a hard threshold: ranks 1 and 5 both count as successes, while rank 6
does not. Inverse normalized rank uses the entire ordering:

- `1.0` means the correct image ranked first;
- approximately `0.5` is the random expectation;
- `0.0` means it ranked last.

NB-004's subject-aggregated value of 0.5332 indicates that correct images tend
to rank somewhat better than random even when they miss the Top-5. That is a
real but small effect.

## Why the live training output looked random

During training, the loss stayed close to:

```text
ln(64) ≈ 4.159
```

That is the approximate random-choice contrastive loss for a batch of 64.
Validation batch Top-5 was also close to its `5/64` chance reference, and the
embedding correlation was near zero.

The final result is consistent with that observation: the model learned a weak
signal, not a dramatic one. Repetition averaging made that weak signal slightly
more visible.

## What the successful package replay proves

The retained checkpoint was copied into an upload package with the official
inference wrapper. The package contains exactly:

```text
submission.py
weights.pt
```

The ZIP is stored outside Git at:

```text
C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-004\NB-004-seed33.zip
```

Its SHA-256 checksum is:

```text
39EF63DA28EB14E0A56D78310F64A4524AD6DF755F53FCAADF8FFBEDFE6E5BB3
```

Local validation established that:

- the official wrapper loads the NeuralBench checkpoint;
- it accepts tensors shaped `(B, 63, 120)`;
- it runs on CUDA;
- it returns finite float32 tensors shaped `(B, 1536)`;
- the official objective loads all 80 THINGS-EEG2 timelines;
- real-data inference and scoring finish successfully;
- the replay reproduces pooled Top-5 2.7465% and subject-aggregated Top-5 3.5%.

This is stronger evidence than merely seeing training finish: it verifies the
complete local submission contract.

## What the result does not prove

NB-004 does not show that:

- EEGNet is competitive with stronger visual EEG encoders;
- 3.5% is stable across random seeds;
- the model generalizes to new participants;
- the 63-channel THINGS model can run on the sealed 32-channel data;
- the warm-up score will equal the NeuralBench subject-aggregated score;
- the model is ready to become the final sealed submission.

It is a successful integration baseline, not the final scientific answer.

## Seeds and fair comparisons

A seed is a recipe for pseudorandom choices such as weight initialization,
batch order, sampling, and dropout. It is not itself a set of weights. Some
runs get luckier, but we do not search for a lucky seed and report it.

Instead, we predeclare seeds such as 33, 34, and 35 and use the same seeds for
every competing method. A method is convincing when its mean performance
improves and the gain is reasonably stable across those runs.

## Recommended next steps

1. Upload the locally validated NB-004 ZIP to the warm-up when ready.
2. Keep the completed NB-002, NB-003, and NB-005 matched-data seed series.
3. Use its 2.7917% mean and 0.2036 percentage-point sample standard deviation
   as the reference for controlled changes.
4. Choose the next experiment after deciding whether participant-held-out
   evaluation should precede the frozen REVE comparison.

Alljoined-1.6M is the higher-priority scientific baseline because its
32-channel Emotiv setup is the closest public match to the private sealed
cohort. NB-004 remains valuable as the verified warm-up integration baseline.
