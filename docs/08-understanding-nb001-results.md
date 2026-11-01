# 08 — Understanding the NB-001 results

NB-001 is the project's reproducible EEGNet mechanics baseline. It repeated the
seed-33 `Xu2024Alljoined` setup used by the historical runs while retaining the
checkpoint and recording the exact configuration, commits, hardware, metrics,
and artifact checksum.

## Executive summary

The run completed successfully for seed 33. Its primary subject-aggregated
Top-5 accuracy was 3.4505% in a 250-image gallery, above the 2.0% simple random
reference and inside the 2.8%–4.3% range of the three historical runs.

This result reproduced the expected behavior of the older baseline but did not
test a modeling improvement. Its decision is `investigate`: retain it as the
mechanics reference, not as evidence that EEGNet is the best architecture.

## What was trained

NB-001 used:

- public `Xu2024Alljoined` data;
- EEGNet with 77,392 trainable parameters;
- seed 33;
- the default NeuralBench image split;
- 1-second EEG epochs from 200 ms before to 800 ms after image onset;
- signals resampled to 120 Hz;
- DINOv2-Giant image targets with 1,536 dimensions;
- a CLIP-style contrastive loss;
- a batch size of 64;
- one sampled EEG-hour per epoch; and
- a 40-epoch training configuration.

The retained best checkpoint came from epoch 36. Training took 594.35 seconds,
approximately 9.9 minutes, on an NVIDIA GeForce RTX 4060 Ti. NeuralBench
reported 66.58 MiB peak GPU memory and 2,169.95 MiB peak process memory.

## Final metric snapshot

| Metric | Result | Simple random reference |
|---|---:|---:|
| Pooled full-retrieval Top-5 | 2.8482% | 2.0000% |
| Instance-aggregated full-retrieval Top-5 | 6.2500% | 2.0000% |
| Subject-aggregated full-retrieval Top-5 | 3.4505% | 2.0000% |
| Subject-aggregated full-retrieval Top-1 | 0.6510% | 0.4000% |
| Pooled mean inverse normalized rank | 0.516282 | approximately 0.5 |
| Instance-aggregated mean inverse normalized rank | 0.562636 | approximately 0.5 |
| Subject-aggregated mean inverse normalized rank | 0.527739 | approximately 0.5 |
| Test loss | 4.159066 | not directly comparable to Top-5 |
| Batch Top-5 | 9.2617% | 7.8125% for a batch of 64 |
| Batch Pearson correlation | 0.000900 | 0.0 |

The gallery contained 250 candidates:

```text
Top-5 chance = 5 / 250 = 2.0%
Top-1 chance = 1 / 250 = 0.4%
```

The primary and secondary metrics stored in the ledger are:

```text
test/full_retrieval/top5_acc_subject-agg = 0.0345052070915699
test/full_retrieval/inv_norm_rank_mean_subject-agg = 0.5277391076087952
```

## Comparison with the historical runs

| Run | Seed | Subject-aggregated Top-5 |
|---|---:|---:|
| HIST-001 | 33 | 2.7995% |
| HIST-002 | 34 | 3.7760% |
| HIST-003 | 35 | 4.2969% |
| NB-001 | 33 | 3.4505% |

NB-001 exceeded the earlier seed-33 result but should not be interpreted as a
0.65 percentage-point modeling gain. The historical provenance was incomplete,
and seed variation across the three old runs was larger than that difference.
The useful conclusion is that the new machine reproduced the historical range
while retaining a verifiable checkpoint.

## Decision and limitations

Decision: `investigate`.

NB-001 established that the GPU environment, NeuralBench training path,
full-retrieval evaluation, checkpoint retention, and result extraction worked
on real EEG data. It did not establish cross-seed stability, sealed-hardware
transfer, or architecture superiority. The 64-channel Xu2024 setup also does
not match the sealed 32-channel acquisition as closely as Xu2025Alljoined.

NB-001 therefore remains a reproducibility reference. NB-002 and its seed
replications are the more relevant scientific baseline for sealed transfer.

## Reproducibility and artifacts

The run used:

- project commit `5e6eb8c39e8d5bc73594df03d2a6d5788ac1e077`;
- competition-kit commit `a66bc23d1a0e686b895c093a642b45c74970758b`;
- NeuralBench 0.4.0; and
- NVIDIA GeForce RTX 4060 Ti hardware.

The retained checkpoint's SHA-256 is:

```text
FF747ADB046670C12F03D48BE36FDE9FCAC0E4E1D1F30939E089C667BD8936A1
```

On the training computer, the resolved configuration is at:

```text
C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-001\20261023T100857Z\resolved-config.yaml
```

The checkpoint is in the external NeuralBench UID directory ending in:

```text
...804-15789d02\best.ckpt
```

Those artifacts intentionally remain outside Git. This report, the experiment
record, and the ledger preserve the findings, but checkpoint reuse requires a
separate verified transfer from the training computer.
