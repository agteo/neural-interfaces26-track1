# Understanding NB-018: the strict EEGNet holdout learns with sufficient exposure

## What NB-018 tested

NB-018 used the same EEGNet recipe as the high-exposure comparison baseline,
but under a stricter evaluation split. Training used 16 participants and
16,340 images. Validation used two different participants and a disjoint
200-image gallery. The remaining two participants and their 200 images were
reserved and never evaluated.

This is a harder question than the earlier public split, where all participants
appeared in every partition. Its score should therefore not be compared
directly with NB-015's 13.15% shared-participant Top-5 result.

## Result

The run completed all 30 planned epochs and 16,890 updates in 1,349.7 seconds.
Its batch validation rank rose from 0.494034 before training to 0.556963 at
epoch 20, then reached a best of **0.562166** at epoch 29. The terminal epoch
was 0.561851, so the curve was nearly flat at the end.

That answers the budget question: the five-epoch NB-017 screen was too short
to judge this transfer setting. A 40-epoch repeat is not the immediate
priority, because the incremental gain after epoch 20 was only about 0.0052.

## What the number means

`val/batch_inv_norm_rank_mean` is a useful training signal, but it evaluates
within mini-batches. It does **not** yet answer whether the model identifies an
image among all 200 held-out validation candidates. The batch Top-5 values
around 11.8% use a batch-sized gallery, not the 200-image gallery.

NB-019 completed that measurement. It loaded NB-018's validation-selected
epoch-29 checkpoint without training, evaluated only the validation loader,
and reached 5.7500% subject-aggregated Top-5 across its 200 images. It never
evaluated the reserved test participants or images. NB-020 now repeats the
training with model seed 34 while asserting the exact same split manifest.

## Checkpoints

The validation-selected `best.ckpt` is epoch 29 / step 16,327 with SHA-256:

`4fd80df477d2d268bebd6325135f06eb5565057410458bd14d560abf37a03e38`

The explicit terminal `final-training.ckpt` was retained at epoch 30 / step
16,890. This verifies the checkpoint correction: terminal state is stored under
an explicit name, rather than relying on Lightning's callback-managed
`last.ckpt`.
