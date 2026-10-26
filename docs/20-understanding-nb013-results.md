# Understanding NB-013: high-exposure EEGNet seed-34 replication

NB-013 repeated NB-009's high-exposure EEGNet protocol while changing only the model/training seed from 33 to 34. The data split seed remained 33.

## Controlled comparison

Both runs used Xu2025Alljoined, the same 20-subject and 200-image test gallery, batch size 64, 40 training epochs, ten data-window-hours per epoch, zero DataLoader workers, validation-based checkpoint selection, and one final test evaluation.

| Run | Model seed | Subject-aggregated Top-5 | Subject-aggregated rank mean |
|---|---:|---:|---:|
| NB-009 | 33 | 10.9750% | 0.747665 |
| NB-013 | 34 | 10.4000% | 0.738902 |

The Top-5 difference is 0.575 percentage points. NB-013 therefore closely reproduces the seed-33 result.

## Training and checkpoint evidence

NB-013 completed all 40 epochs, 22,520 updates, and 1,441,280 example presentations. Its validation rank continued to rise through the final epoch, reaching 0.580872. The selected checkpoint is epoch 39 / step 22,520 with SHA-256:

b525bbff60b3bf4e526a831285c878c61083898981851a9500722c776033da6d

The final test was run once after validation-selected training. The retained raw log confirms the 200 available labels; the size=250 metric suffix remains the callback's requested cap rather than a different gallery.

## What this means

The high-exposure EEGNet result is no longer plausibly explained only by a lucky seed-33 outcome. Across seeds 33 and 34, the mean subject-aggregated Top-5 is 10.6875% with a sample standard deviation of 0.4066 percentage points.

This is still only two seeds and still uses a split that shares participants and images across partitions. The next planned replication is seed 35 under the identical high-exposure protocol. After that, the three-seed result should become the internal comparison baseline before we test a different modeling change or a stricter transfer split.
