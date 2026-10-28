# ATCNet short-window configuration: NB-034 and NB-035

## Why this is a separate branch

NB-033 provided encouraging evidence for a fixed pre-stimulus mask on the
strict held-out participant/image protocol. NB-034 and NB-035 do not tune that
mask. They begin a separate high-upside question: can a deliberately stronger
spatial-temporal EEG encoder learn this same strict task?

Both runs retain the exact split-seed-33 manifest, model/data seed 33, ten
data-window-hours per epoch, zero DataLoader workers, and the fixed 24/120
post-preprocessing mask. They do not run the reserved test loader or
full-gallery retrieval. Their three-epoch validation rank is only a technical
signal, not a Top-5 result and not a comparison with the EEGNet baseline.

## What went wrong in NB-034

The installed ATCNet defaults were designed for a longer EEG window. Our strict
input is 120 samples, but the defaults required 616. NeuralBench therefore
warned and automatically rescaled the architecture by 0.19. The resulting
model had 65,904 parameters—smaller than the 76,880-parameter EEGNet baseline.

It ran, but that fallback was not the intended architecture experiment. The
correct conclusion from NB-034 was not that ATCNet was weak; it was that we
needed to specify a viable short-window design before spending a 30-epoch
budget.

NB-034 also exposed a bookkeeping bug: candidate snapshots could be associated
with a validation metric from the preceding epoch. Its physical curve and
checkpoint state showed that `candidate-step=01126.ckpt` was the true best
state. The runner was then changed to log metrics at validation end.

## NB-035's deliberate 120-sample design

NB-035 specifies rather than inherits ATCNet's temporal structure:

- 32 initial convolution filters, depth multiplier 2;
- temporal kernels 24 and 8, pooling 4 and 4;
- three temporal windows;
- two attention heads, each of dimension 16; and
- a depth-2 temporal-convolution block with kernel 3.

The required input length is:

```text
(windows + ((TCN kernel - 1) × 2^(TCN depth - 1) + 1) - 1) × pool1 × pool2
= (3 + ((3 - 1) × 2^(2 - 1) + 1) - 1) × 4 × 4
= 112 samples
```

Because 112 is below the task's unchanged 120 samples, no automatic rescaling
was required. The smoke run constructed a 510,624-parameter ATCNet—large
enough to be a real architecture comparison, while remaining comfortably
within local memory.

## NB-035 result and checkpoint audit

NB-035 completed three epochs / 1,689 updates in 249.253 seconds. Reported
peak memory was 118.39 MiB GPU and 8,527.27 MiB CPU. Its validation-rank curve
was:

| Point | Validation rank |
|---|---:|
| Before training | 0.5004453 |
| Epoch 0 | 0.5001820 |
| Epoch 1 | 0.5051590 |
| Epoch 2 | **0.5058675** |

The final candidate `candidate-step=01689.ckpt` is the selected state. Its
stored epoch/step (2 / 1,689), matching validation event, callback best score,
and SHA-256 (`84bac224...4402946fbb`) all agree. This confirms that the
validation-end telemetry repair addresses NB-034's stale-metric association.

The run did emit PyTorch's standard same-padding notice for an even temporal
kernel. That is an implementation/performance detail about creating a
zero-padded copy, not the harmful ATCNet auto-rescaling behavior, and it did
not interrupt training.

## What this establishes — and what it does not

Established:

- the explicit ATCNet genuinely fits the 120-sample task window;
- the local machine can train it with the existing safe-resume/checkpoint
  chain; and
- selected-checkpoint provenance is now internally consistent.

Not established:

- a better full-gallery Top-5 score than EEGNet;
- robustness across model seeds or the second strict split; or
- any effect from participant-invariant training, which remains a separate
  future change.

The eligible next comparison is a fresh 30-epoch run using exactly this
explicit ATCNet configuration, the fixed strict manifest, and validation-only
selection. Only after its selected checkpoint receives the same full-gallery
validation evaluation can we judge model quality.
