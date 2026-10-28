# ATCNet 30-epoch confirmation: NB-036

## Question

After NB-035 verified the explicit 120-sample ATCNet could run without being
silently resized, NB-036 asked whether that exact configuration could learn
under the same 30-epoch strict budget used for the EEGNet transfer baselines.

It retained all scientifically relevant conditions: the split-seed-33 strict
manifest, model/data seed 33, 16/2/2 participant split, 16,340/200/200 image
galleries, ten data-window-hours per epoch, zero DataLoader workers, and the
fixed 24/120 pre-stimulus mask. The reserved test loader was disabled.

## Training result

The 510,624-parameter ATCNet completed 30 epochs / 16,890 updates in 2,307.17
seconds (38.45 minutes). No ATCNet automatic-rescaling warning occurred.
Reported peak memory was 118.39 MiB GPU and 8,470.59 MiB CPU.

| Point | Validation rank | Validation loss |
|---|---:|---:|
| Before training | 0.5004453 | 4.1465282 |
| Epoch 10 | 0.5520104 | 4.1393056 |
| Epoch 20 review | 0.5809199 | 4.1109939 |
| Best: epoch 28 | **0.5841157** | **4.1057773** |
| Terminal: epoch 29 | 0.5836039 | 4.1063256 |

The continued rise through epoch 20 and late best epoch show that the
three-epoch NB-035 smoke run was far too short to assess this architecture.
The small terminal dip after epoch 28 is normal checkpoint-selection behavior,
not a failure or a reason to extend training immediately.

## What is encouraging

NB-036's selected batch rank is 0.5841157. The directly comparable masked
EEGNet training run, NB-030, reached 0.5681418 on the same manifest and seed.
The difference is +0.0159739.

That makes ATCNet a worthwhile candidate for the deciding measurement. It does
not yet mean ATCNet is better: batch inverse-normalized rank is a validation
proxy, whereas the strict baseline comparison is subject-aggregated Top-5 over
the complete 200-image gallery.

## Checkpoint integrity

NB-036 selected `candidate-step=16327.ckpt`. The candidate's stored state
(epoch 28 / step 16,327), the matching validation event, and callback best
score all identify 0.5841157. `selected.ckpt` is an exact copy with SHA-256
`e1bcfb1b9a2ccf6c0c6fc0255c76b9e8819d96a483fdde497cd17ff54a4ae680`.

This is the file NB-037 must evaluate. `last.ckpt` is retained only for safe
full-state resumption, and `final-training.ckpt` represents terminal—not
validation-selected—weights.

## NB-037 retrieval result

NB-037 loaded that exact selected file, applied the same 24-sample mask, and
passed only the strict validation loader to the evaluator. It reached **5.50%
subject-aggregated Top-5** and 0.6334673 subject-aggregated inverse-normalized
mean rank over the 200-image gallery. The artifact confirms that the reserved
test loader was not supplied.

The result is 0.75 percentage points below paired masked EEGNet NB-031's 6.25%
Top-5 and 0.25 points below unmasked NB-019's 5.75%. The stronger batch-rank
proxy did not turn into a stronger retrieval result. Reject this explicit
ATCNet recipe without further tuning or seed replication; it does not reject
ATCNet as an architecture family.

## Why this path is parked

We are parking the **specific explicit ATCNet recipe**, not concluding that
every larger EEG model is unsuitable. It had three real successes: the
short-window configuration avoided the automatic scaling that invalidated
NB-034, it fit safely on the local machine, and it achieved a higher average
batch-rank proxy than paired EEGNet. Those are implementation and training
signals, not the competition-relevant retrieval result.

The final decision follows the stronger measurement. In a 200-image gallery,
the objective is to place the correct image among the first five candidates.
Average rank can improve when many correct images move moderately closer to the
front without crossing that Top-5 boundary. That is consistent with NB-036's
better rank proxy but NB-037's lower Top-5. Repeating seeds of this exact model
would therefore spend considerable compute testing a recipe that has already
lost its paired quality comparison.

The disciplined response is to preserve the ATCNet artifacts and the useful
short-window/checkpoint fixes, but direct the next GPU budget to the unresolved
question with positive evidence: whether the fixed pre-stimulus mask helps
another model seed. A future ATCNet return needs a materially different,
predeclared architecture or subject-transfer hypothesis and must again be
judged by full-gallery retrieval.

The recommended next experiment is the model-seed-34 replication of the
promising NB-033 mask path on the second strict split. It changes only model
initialization from the paired unmasked NB-028/NB-029 baseline and is decided
by a separate full-gallery validation retrieval result.
