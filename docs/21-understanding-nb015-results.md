# Understanding NB-015: the high-exposure EEGNet comparison baseline

NB-015 completed the third planned replication of the high-exposure EEGNet
recipe. It changed only the model/training seed to 35; the public dataset,
data split seed, model, batch size, exposure, validation selection, and final
test protocol matched NB-009 and NB-013.

## Result

| Run | Model seed | Subject-aggregated Top-5 | Subject-aggregated rank mean |
|---|---:|---:|---:|
| NB-009 | 33 | 10.9750% | 0.747665 |
| NB-013 | 34 | 10.4000% | 0.738902 |
| NB-015 | 35 | 13.1500% | 0.754856 |

The three-seed Top-5 mean is **11.5083%**, with sample standard deviation
**1.4505 percentage points**. That range reflects ordinary seed variation; it
does not mean seed 35 is a new architecture or a separately established model
improvement.

For comparison, the earlier low-exposure EEGNet series (NB-002/003/005) had a
mean subject-aggregated Top-5 of 2.7917%. The controlled change that explains
the large difference is training exposure: 40 epochs of ten window-hours per
epoch instead of 40 epochs of one window-hour per epoch.

## What is frozen now

Use this recipe as the **comparison baseline** for later ideas:

- EEGNet trained from scratch;
- Xu2025Alljoined with data split seed 33;
- model seeds 33, 34, and 35 for comparisons that need a seed series;
- 40 epochs, ten window-hours per epoch, batch size 64, zero workers;
- full validation every epoch to select a checkpoint; and
- one final full-retrieval test evaluation, rather than test-driven tuning.

NB-015 selected its final epoch-39 checkpoint after 22,520 optimizer updates.
Its validation rank rose from 0.4987 after the first epoch to 0.5835 at the
selected checkpoint. The retained checkpoint is external to Git and has
SHA-256 `670597fd6e0f4a6ed098d47976518aac03472dce2a720e897af5ddffcdefd5c4`.

## What this does and does not show

The evidence supports the statement that the high-exposure EEGNet recipe works
reliably on this public, fixed-split protocol. It does not yet establish the
competition's harder target: transfer to unseen participants, unseen images,
and different acquisition hardware. The current split shares participants
across train, validation, and test.

The public test gallery has now served its predeclared role in the three-seed
replication. Treat the EEGNet configuration as frozen. New model ideas should
use validation-only screens first and eventually participant-and-image-held-out
evaluation, rather than making many more test-driven choices against this same
gallery.

## Next branch

NB-016 is a short validation-only selective REVE fine-tuning gate. It freezes
21 of REVE's 22 transformer blocks, updates only the last block with a small
learning rate, and trains the new retrieval head normally. This tests whether
the frozen REVE probe failed because it could not adapt to this specific task,
while retaining most of REVE's pretrained EEG representation.
