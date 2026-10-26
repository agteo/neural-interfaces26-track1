# Understanding Xu2025Alljoined training exposure

This note explains why a setting such as `max_neuro_hours_per_epoch=10` is
possible in the Xu2025Alljoined experiments, and what it means. It is based on
the local dataset README, NB-009's resolved configuration, and its persisted
batch count.

## Two meanings of “epoch”

An **EEG window** is a one-second segment extracted around one image event.
For NB-009, the window starts 0.2 seconds before the image and ends 0.8 seconds
after it. A **training epoch** is one model-training cycle using a selected
amount of such windows. It is not the one-second EEG window itself.

## Why the dataset is large

Xu2025Alljoined (Alljoined-1.6M) contains 20 participants. Most completed four
sessions of 19 five-minute RSVP runs; one participant has a recorded retake.
That yields about 83,520 image presentations per participant and more than
1.6 million presentations overall.

Images flash for 100 ms with a 100 ms blank interval. The model's one-second
response windows therefore overlap neighbouring RSVP events in the continuous
recording; they are still separate supervised examples because each is aligned
to a different image trigger.

The approximate per-participant accounting is:

| Source of examples | Presentations per participant |
|---|---:|
| All image presentations | 83,520 |
| Held-out test-image presentations (200 images × about 80 repeats) | 16,000 |
| Remaining training-image presentations | about 67,520 |
| Training portion after the 20% validation-by-timeline split | about 54,000 |

Across 20 participants, this leaves approximately 1.08 million one-second
candidate training windows: roughly 300 hours of EEG-window exposure. These
are rounded figures because the predefined timeline split and one participant's
retake make the exact count nonuniform.

## What one versus ten window-hours changes

With a one-second window, the cap converts directly:

| Setting | Approximate windows available in one training epoch |
|---|---:|
| `max_neuro_hours_per_epoch=1` | 3,600 |
| `max_neuro_hours_per_epoch=10` | 36,000 |

NB-009 confirms the latter operationally: it executed 563 batches of 64
examples per epoch, or 36,032 example presentations. That is the expected
rounding of ten one-second window-hours.

Ten hours is about 3% of the approximately 300-hour training pool in one
epoch. Across 40 epochs, NB-009 drew about 400 window-hours / 1.44 million
example presentations. Windows can recur across epochs; that is ordinary
training reuse within the training split, not use of held-out test images.

For contrast, NB-006 used one window-hour for each of 40 epochs: about 40
window-hours / 145,920 presentations total. Thus NB-009 gave the same EEGNet
model about ten times the training exposure. This is the main controlled
explanation for its substantially stronger one-seed result; it is not a change
in test gallery or a resume artifact.

## What this does not prove

The existing split still shares participants between training, validation and
test. More exposure establishes that the model was undertrained under the old
budget; it does not itself establish transfer to unseen participants. Future
promotion still requires comparable additional seeds and a participant/image
holdout protocol.
