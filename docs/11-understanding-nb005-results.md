# 11 — Understanding the NB-005 results

NB-005 is the seed-35 replication that completes the predeclared three-seed
EEGNet baseline on `Xu2025Alljoined` / Alljoined-1.6M. It changes only the
random seed relative to NB-002 and NB-003.

## Executive summary

NB-005 completed successfully and achieved 3.0250% subject-aggregated Top-5.
Together, the three matched baseline runs scored 2.7000%, 2.6500%, and 3.0250%.
Their mean is 2.7917%, with a sample standard deviation of 0.2036 percentage
points and a total range of 0.3750 percentage points.

The result promotes this three-seed EEGNet series as the reproducible reference
for future controlled experiments. It does not promote EEGNet as a strong or
final competition model: the mean remains only modestly above the 2.5% random
Top-5 reference for a 200-image gallery.

## NB-005 final metrics

| Metric | Result | Simple random reference |
|---|---:|---:|
| Pooled full-retrieval Top-5 | 2.6248% | 2.5000% |
| Instance-aggregated full-retrieval Top-5 | 3.0000% | 2.5000% |
| Subject-aggregated full-retrieval Top-5 | 3.0250% | 2.5000% |
| Subject-aggregated full-retrieval Top-1 | 0.4250% | 0.5000% |
| Pooled mean inverse normalized rank | 0.506436 | approximately 0.5 |
| Instance-aggregated mean inverse normalized rank | 0.530302 | approximately 0.5 |
| Subject-aggregated mean inverse normalized rank | 0.519931 | approximately 0.5 |
| Subject-aggregated median inverse normalized rank | 0.527638 | approximately 0.5 |
| Test loss | 4.160413 | not directly comparable to Top-5 |
| Batch Top-5 | 8.1078% | 7.8125% for a batch of 64 |
| Batch Pearson correlation | 0.000279 | 0.0 |

The primary metric's exact stored value is:

```text
test/full_retrieval/top5_acc_subject-agg = 0.030249999836087227
```

## Three-seed baseline

| Experiment | Seed | Subject-aggregated Top-5 | Mean inverse normalized rank | Training time |
|---|---:|---:|---:|---:|
| NB-002 | 33 | 2.7000% | 0.520971 | 9,555.74 s |
| NB-003 | 34 | 2.6500% | 0.510489 | 9,394.47 s |
| NB-005 | 35 | 3.0250% | 0.519931 | 10,028.70 s |

Summary of the primary metric:

```text
Mean:                2.7917%
Sample standard dev: 0.2036 percentage points
Minimum:             2.6500%
Maximum:             3.0250%
Range:               0.3750 percentage points
Random Top-5:        2.5000%
```

The seeds agree closely enough to provide a useful reference distribution.
Future one-seed changes smaller than a few tenths of a percentage point should
be treated cautiously and confirmed across the same seeds.

## Interpretation

The three runs consistently recover a weak signal above random. NB-005 has the
best subject-aggregated Top-5 of the series, but selecting seed 35 as “the best
model” would be the wrong conclusion. Seeds are replications used to estimate
variation, not hyperparameters to optimize.

The mean inverse normalized rank is also slightly above 0.5 in every run. This
suggests that correct images tend to rank somewhat better than random even when
they do not reach the Top-5. However, batch Pearson correlations remain close
to zero and the gains over chance are small.

The baseline therefore serves two purposes:

1. it proves the matched 32-channel data and training pipeline are repeatable;
2. it gives future model changes a quantitative reference that includes seed
   variation.

## Decision

Decision: `promote` as the comparison baseline.

This is a scoped promotion. Future methods should be compared against the
three-run mean and spread using the same dataset, split, seed list, training
budget, retrieval metric, and checkpoint policy. EEGNet itself is not yet
promoted as a final sealed submission model.

## Reproducibility

NB-005 used:

- project commit `86ac006d430bfed873c8ebf031ac17f5885b22a7`;
- competition-kit commit `a66bc23d1a0e686b895c093a642b45c74970758b`;
- NeuralBench 0.4.0;
- NVIDIA GeForce RTX 4060 Ti;
- 76,880 trainable parameters; and
- 10,028.70 seconds of training, approximately 2 hours 47 minutes.

The retained checkpoint came from epoch 39. Its SHA-256 is:

```text
69CE92450FDFA3EF117A7C62B99C5C953CF78E451E77423042F8491924443341
```

The external resolved configuration is at:

```text
C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-005\20261024T122736Z\resolved-config.yaml
```

The checkpoint is in the external NeuralBench UID directory ending in:

```text
...804-64887def\best.ckpt
```

The checkpoint, resolved configuration, raw job, dataset, and caches remain
outside Git. This report, the experiment record, and the ledger preserve the
portable findings.

## What should happen next

The baseline seed series is complete. Before broad model tuning, the next
strategic decision is whether to establish a participant-held-out evaluation
baseline first or proceed directly to the planned frozen REVE comparison. A
participant-held-out split better matches unseen-participant transfer, while a
REVE probe is the first planned encoder comparison. Whichever is chosen, its
baseline and changed run must share the same evaluation protocol.
