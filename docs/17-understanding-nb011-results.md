# Understanding NB-011: frozen REVE gate

NB-011 was the first score-relevant test of the pretrained REVE base model.

## Controlled comparison

- Frozen REVE backbone; mean-pooled linear retrieval head only.
- Matched NB-008's seed 33, batch size 64, five training epochs, ten
  data-window-hours per epoch, zero workers, and validation-only selection.
- REVE used its required 200 Hz input and channel-coordinate handling.
- The held-out test split was disabled, so NB-011 has no Top-5 score to compare
  directly with NB-009's 10.975% test result.

## Gate result

| Validation point | Global step | Batch inverse-normalized rank mean |
|---|---:|---:|
| After training epoch 3 | 1,688 | 0.5104412436 |
| Final post-training validation | 2,815 | 0.5130808950 |

The predeclared pass threshold was 0.5124175549 (NB-008's final validation
result). NB-011 exceeded it by 0.0006633400, a very small margin. It passes the
operational gate, but does not show REVE is superior.

The original gate JSON calls the final validation “epoch 6.” The persisted CSV
and update count show five training epochs: Lightning assigned its current epoch
counter to the extra post-training validation. No sixth training epoch occurred.

## Runtime and decision

Reported training time was 1,041.60 seconds; peak GPU memory was 451.52 MiB and
peak CPU memory was 8,527.49 MiB. Full best and last checkpoints were retained.
The external selected checkpoint SHA-256 is
`A17FF8A71CCF5BE4283917166A0E1D07E3571A040FEEC3451C6EA1298673ADC5`.

The frozen probe is mechanically viable and narrowly clears the cheap screen.
It earns a longer validation-selected REVE confirmation before any test
comparison. It does not displace high-exposure EEGNet: NB-009 has a much
stronger one-seed test result, while NB-011 has only a near-threshold validation
proxy.
