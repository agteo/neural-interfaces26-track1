# 13 — Understanding the NB-009 results

## Executive summary

NB-009 tested whether the matched-data EEGNet baseline was simply receiving
too little training. It retained the model, data configuration, seed, batch
size, and zero-worker loading profile from NB-006, while increasing the
training cap from one to ten window-hours per epoch.

The run completed all 40 epochs, despite a machine hang during epoch-31
validation. A full Lightning checkpoint saved after epoch 30 was validated and
resumed in a new artifact folder; the incomplete validation was re-run. The
validation-selected epoch-37 checkpoint reported **10.9750%**
subject-aggregated Top-5 retrieval accuracy.

This is compelling evidence that the original 2,280-update budget was
underexposed. It is a clean numerical comparison with NB-006: both runs use
the same 200 unique test images and 5,068 test batches. The `_size=250` suffix
is NeuralBench's requested retrieval cap; both logs warn that only 200 labels
exist and evaluate those available labels. This remains a one-seed result, so
it is not yet a promotion of the configuration.

## Final metrics

| Metric | NB-009 result |
|---|---:|
| Subject-aggregated Top-5 | 10.9750% |
| Subject-aggregated Top-1 | 2.8250% |
| Subject-aggregated mean inverse normalized rank | 0.747665 |
| Instance-aggregated Top-5 | 21.0000% |
| Pooled Top-5 | 4.2273% |
| Distinct test images | 200 |
| Random Top-5 reference | 2.5000% |
| Selected validation rank | approximately 0.5795 |
| Selected checkpoint | epoch 37 / step 21,394 |

The stored primary value is:

```text
test/full_retrieval/top5_acc_subject-agg = 0.10975000262260437
```

## Training exposure and curve

| Quantity | NB-006 control | NB-009 confirmation |
|---|---:|---:|
| Epochs | 40 | 40 |
| Updates | 2,280 | 22,520 |
| Presentations | 145,920 | 1,441,280 |
| Approximate train-set passes | 0.137 | 1.35 |
| Validation rank, late run | about 0.5088 | about 0.5795 |

NB-009's validation rank climbed steadily through the later epochs: 0.5586 at
epoch 16, 0.5782 at epoch 30, and approximately 0.5795 near the selected
epoch. Validation loss decreased from about 4.1358 to 4.1214. The epoch-37
checkpoint is the selection authority; it was chosen by the predeclared
validation metric rather than test performance.

## Interruption and resume

The original artifact root reached epoch 30 and then the machine hung during
epoch-31 validation. Its full `last.ckpt` contained model, optimizer,
scheduler, loop, and callback state at epoch 30 / step 17,453. The resume run
restored that state and completed epochs 31--39. The combined epoch callbacks
took 11,297.80 seconds, excluding interruption downtime and final testing.

The retained selected checkpoint is external to Git:

```text
C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-009\20261026T034346496003Z\runs\nb009-5499118e3d087d536726\best.ckpt
SHA-256: 0a9440198f1c29bda414ac46e27fd6a3b59b4050904470a992a4d1860d6bb171
```

## What we can and cannot conclude

We can conclude that much more exposure made EEGNet's retrieval signal
substantially stronger: NB-009's 10.9750% is directly comparable with NB-006's
3.1250% on the same test setup. The next requirement for promotion is repeated
evidence, not gallery reconciliation. The next agreed task, NB-010, is a REVE
readiness smoke test; it makes no model-quality claim.

## Next step

Run NB-010 from the repository root with the repository virtual environment:

```powershell
& .\.venv\Scripts\python.exe scripts\run_nb010.py
```

It downloads/builds the pretrained REVE setup if needed, runs only two tiny
debug epochs, disables the test phase, and makes no model-quality claim.
