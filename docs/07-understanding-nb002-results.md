# 07 — Understanding the NB-002 results

NB-002 is the first completed EEGNet baseline on `Xu2025Alljoined`
(Alljoined-1.6M), the public 32-channel dataset that most closely matches the
sealed Track 1 acquisition setup. This report preserves the result in Git so it
can be reviewed on a computer that does not have the training machine's caches,
checkpoint, or NeuralBench job files.

## Executive summary

The run completed successfully for seed 33, trained for all 40 epochs, and
retained the best checkpoint from epoch 39. Its primary subject-aggregated
Top-5 accuracy was 2.7000%, compared with a simple random reference of 2.5000%
for a 200-image gallery.

This is a weak positive result from one seed. It establishes that the matched
data pipeline works, but it does not establish a stable baseline or justify a
model promotion. The recorded decision is `investigate`. NB-003 subsequently
completed the seed-34 replication at 2.65%, and NB-005 completed seed 35 at
3.025%. The finished three-seed mean is 2.7917%.

## What was trained

NB-002 used:

- public `Xu2025Alljoined` / Alljoined-1.6M data;
- the 32-channel acquisition setup used as the sealed-evaluation proxy;
- EEGNet with 76,880 trainable parameters;
- seed 33;
- the default NeuralBench predefined image split;
- 1-second EEG epochs from 200 ms before to 800 ms after image onset;
- signals resampled to 120 Hz;
- DINOv2-Giant image targets with 1,536 dimensions;
- a CLIP-style contrastive loss;
- a batch size of 64;
- one sampled EEG-hour per epoch; and
- all 40 configured epochs.

Training took 9,555.74 seconds, approximately 2 hours 39 minutes, on an NVIDIA
GeForce RTX 4060 Ti. NeuralBench reported 4,380.32 MiB peak GPU memory and
8,967.89 MiB peak process memory. Dataset download and cache preparation are
not represented by the training-time value.

## Final metric snapshot

The complete final evaluation result recovered from the finished NeuralBench
job is recorded below. Percentages are shown for readability; the experiment
record and ledger retain the raw decimal values.

| Metric | Result | Simple random reference |
|---|---:|---:|
| Pooled full-retrieval Top-5 | 2.6430% | 2.5000% |
| Instance-aggregated full-retrieval Top-5 | 3.0000% | 2.5000% |
| Subject-aggregated full-retrieval Top-5 | 2.7000% | 2.5000% |
| Subject-aggregated full-retrieval Top-1 | 0.6000% | 0.5000% |
| Pooled mean inverse normalized rank | 0.507190 | approximately 0.5 |
| Instance-aggregated mean inverse normalized rank | 0.527512 | approximately 0.5 |
| Subject-aggregated mean inverse normalized rank | 0.520971 | approximately 0.5 |
| Subject-aggregated median inverse normalized rank | 0.527638 | approximately 0.5 |
| Test loss | 4.159626 | not directly comparable to Top-5 |
| Batch Top-5 | 8.2262% | 7.8125% for a batch of 64 |
| Batch mean inverse normalized rank | 0.507194 | approximately 0.5 |
| Batch Pearson correlation | 0.000378 | 0.0 |

The gallery contained 200 candidates, so the simple random references are:

```text
Top-5 chance = 5 / 200 = 2.5%
Top-1 chance = 1 / 200 = 0.5%
```

The primary metric's exact stored value is:

```text
test/full_retrieval/top5_acc_subject-agg = 0.027000000700354576
```

The secondary metric's exact stored value is:

```text
test/full_retrieval/inv_norm_rank_mean_subject-agg = 0.5209710597991943
```

## Interpretation

The three Top-5 variants answer slightly different questions:

- pooled Top-5 scores individual EEG examples;
- instance aggregation combines repeated predictions for the same underlying
  instance before retrieval;
- subject aggregation combines the relevant repeated predictions within each
  participant before scoring.

Aggregation can reduce EEG noise, but NB-002 does not show a uniformly large
gain: instance aggregation reached 3.0%, while subject aggregation reached
2.7%. All three values are close to the 2.5% random reference.

The inverse normalized rank metrics are slightly above their approximate 0.5
random expectation. This suggests that the correct images tend to rank a bit
better than random even when they miss the Top-5 threshold. The near-zero batch
Pearson correlation and near-random contrastive loss are consistent with only a
weak learned signal.

The result should not be compared directly with NB-001 or NB-004 as though the
score difference measured a model improvement. Those experiments use different
datasets and candidate galleries. NB-002's scientific value is that it starts
a controlled, matched-data seed series.

## Decision and limitations

Decision: `investigate`.

NB-002 proves that:

- the Alljoined-1.6M dataset can be downloaded and prepared on Windows;
- the project runner works around NeuralBench's Unix-only `resource` import;
- EEGNet can train and evaluate on the matched 32-channel dataset;
- the complete 40-epoch run produces finite full-retrieval metrics; and
- the best checkpoint is retained.

NB-002 does not prove that:

- the 2.7% result is stable across random seeds;
- EEGNet is better than another architecture on this dataset;
- the small margin above random will transfer to unseen sealed participants;
- seed 33 is representative; or
- this checkpoint should be promoted as a final submission model.

NB-003 (seed 34) subsequently produced 2.65%, and NB-005 (seed 35) produced
3.025%. Together, the three runs define the promoted comparison baseline, not
a promoted final model.

## Reproducibility and artifact locations

The run used:

- project commit `95fed6a3ca38e7df8b0034d83c9c0da284b93cfa`;
- competition-kit commit `a66bc23d1a0e686b895c093a642b45c74970758b`;
- NeuralBench 0.4.0; and
- NVIDIA GeForce RTX 4060 Ti hardware.

The retained checkpoint's SHA-256 is:

```text
C96240F7A6FD48AB58687755E51350F5B8B6F7894DD04088C05B225229C2D4C5
```

On the training computer, the portable resolved configuration is at:

```text
C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-002\20261024T055257Z\resolved-config.yaml
```

The checkpoint is in the external NeuralBench UID directory ending in:

```text
...804-be64beec\best.ckpt
```

The resolved configuration, checkpoint, raw NeuralBench job, dataset, and
caches intentionally remain outside Git. A fresh repository pull contains this
report, the compact experiment record, the ledger row, and the NB-002/NB-003
runner scripts. It does not contain enough data to reload the trained model
without separately transferring the checkpoint.

## Next steps

1. Preserve the completed three-seed mean and spread as the matched baseline.
2. Decide whether to establish participant-held-out evaluation before changing
   the model.
3. When the evaluation protocol is fixed, begin the first controlled model
   comparison, currently expected to be a frozen REVE probe.
