# Understanding NB-012: full frozen-REVE confirmation

NB-012 tested whether the pretrained REVE base model, used as a frozen backbone
with a mean-pooled linear retrieval head, could match the high-exposure EEGNet
result from NB-009.

## Controlled comparison

Both NB-012 and NB-009 used Xu2025Alljoined, seed 33, batch size 64, 40
training epochs, ten data-window-hours per epoch, zero DataLoader workers, full
validation for checkpoint selection, and one held-out test evaluation after
training. The test gallery contains 200 images and 20 subjects in both runs.

The intentional modeling difference was frozen pretrained REVE with required
200 Hz preprocessing, compared with EEGNet trained from scratch using its
120 Hz preprocessing.

## Result

| Run | Model | Subject-aggregated Top-5 | Subject-aggregated rank mean |
|---|---|---:|---:|
| NB-009 | EEGNet | 10.9750% | 0.747665 |
| NB-012 | frozen REVE linear probe | 4.5000% | 0.568089 |

Frozen REVE was lower by 6.475 percentage points in Top-5 accuracy. It achieved
about 41% of NB-009's Top-5 score at the same training exposure.

## Training and selection evidence

NB-012 resumed safely from an epoch-28 / step-16,327 checkpoint after a planned
laptop break, then completed 40 training epochs and 22,520 updates in total.
That is 1,441,280 sample presentations. The validation-selected checkpoint was
epoch 38 / step 21,957; it is retained outside Git with SHA-256
`41f63d6ed8007b95116ef5712f2203973d4bfdf35e3bc296da953c7f8b0e430d`.

The combined per-epoch callback time across the initial and resumed artifacts
was 18,504.59 seconds. The `training_time_s` field in the final artifact is
4,057.17 seconds because it covers only the resumed process; it is not the
full experiment duration.

## Decision

Reject the frozen-REVE linear-probe configuration for the current matched
protocol. The narrow short-run gate pass did not translate into a competitive
test result. This does not rule out REVE with a different adaptation method,
such as carefully scoped fine-tuning, but it is not the best next use of local
compute. The next priority is an EEGNet high-exposure seed-34 replication.
