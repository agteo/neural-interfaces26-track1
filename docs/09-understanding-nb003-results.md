# 09 — Understanding the NB-003 results

NB-003 is the seed-34 replication of the matched `Xu2025Alljoined` EEGNet
baseline. It changes only the random seed from NB-002.

## Result

The run completed all 40 epochs and retained the best checkpoint from epoch 39.
Subject-aggregated full-retrieval Top-5 was 2.6500%, compared with 2.7000% for
NB-002 and a simple random reference of 2.5000% for the 200-image gallery.

| Metric | NB-002 seed 33 | NB-003 seed 34 |
|---|---:|---:|
| Subject-aggregated Top-5 | 2.7000% | 2.6500% |
| Pooled Top-5 | 2.6430% | 2.6078% |
| Subject-aggregated Top-1 | 0.6000% | 0.4750% |
| Subject-aggregated mean inverse normalized rank | 0.520971 | 0.510489 |

The two primary scores differ by only 0.05 percentage points. Their mean is
2.6750%, but two seeds are not enough to finalize the baseline variance.

## Interpretation and decision

Decision: `investigate`.

NB-003 closely replicated NB-002, which suggests the weak matched-data result
is not unique to seed 33. NB-005 subsequently completed the predeclared series
with 3.025% subject-aggregated Top-5. The finished three-seed mean is 2.7917%,
with a sample standard deviation of 0.2036 percentage points.

## Reproducibility

- Project commit: `cbc6b97cf1ce00ff96354f9a9f3e58b3374106b7`
- Competition-kit commit: `a66bc23d1a0e686b895c093a642b45c74970758b`
- Training time: 9,394.47 seconds (approximately 2 hours 37 minutes)
- Hardware: NVIDIA GeForce RTX 4060 Ti
- Trainable parameters: 76,880
- Checkpoint SHA-256:
  `CD59389C5EA3E41BA41924A2F7F7F6EE184B50482583DA34CA0DE9717CEAFAFA`
- External resolved configuration:
  `C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-003\20261024T093241Z\resolved-config.yaml`

The checkpoint, resolved configuration, raw job, dataset, and caches remain
outside Git. This summary and the experiment record preserve the portable
findings.
