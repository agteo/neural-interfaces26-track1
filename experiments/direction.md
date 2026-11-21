# General experiment direction

This is the high-level strategy for Track 1. It explains *why* experiments
are ordered as they are. `plan.md` contains the actionable run sequence and
`ledger.csv` records individual results.

## North star

Given one EEG epoch recorded while a person views an image, predict that
image's 1,536-dimensional DINOv2 embedding well enough that the true image
appears in the top five retrieved candidates.

The sealed challenge is not only image decoding. It requires transfer to both
unseen images and unseen participants, using a 32-channel Emotiv acquisition
protocol. A useful experiment is one that increases confidence in that kind of
transfer.

## Direction 1 — establish a reproducible baseline

Start with the smallest complete real-data loop:

```text
Xu2024Alljoined + EEGNet + one seed
→ retained checkpoint
→ submission wrapper reload
→ one real warm-up upload
```

This phase is successful when the full pipeline works, even if the score is
modest. Do not change the model or preprocessing until the checkpoint, metric,
and submission package are all reproducible.

## Direction 2 — match the sealed setting

Move to `Xu2025Alljoined` / Alljoined-1.6M after the first baseline works.
It is the closest public match to the sealed cohort: 32 channels, 256 Hz, and
the same image-viewing acquisition protocol.

The first question is not “what architecture is best?” It is:

> Can the unchanged baseline produce stable results on the matched public
> dataset across several seeds?

Use seeds 33, 34, and 35 before interpreting a small score difference as an
improvement.

## Direction 3 — test one source of improvement at a time

Before changing architecture, establish whether the current EEGNet budget is
adequate. The matched three-seed series used only 0.137 dataset pass equivalents
per run, and its learning curves were not retained. Similar endpoint scores
across seeds do not establish convergence.

The next steps are:

1. `NB-006` completed the instrumented seed-33 one-window-hour control. `NB-007`
   rejected four-worker loading on the low-RAM laptop: it was stable but slower
   end-to-end. Use `num_workers=0` for local comparison-grade work.
2. `NB-008`, a seed-33 five-epoch, ten-window-hours-per-epoch exposure
   gate. Keep the data, model, batch size and split fixed; validate the complete
   validation set at epochs 3 and 5, and do not run the test phase. Continue to
   the full 40-epoch exposure comparison only if the final validation proxy
   exceeds NB-006's best observed value (0.508775). It passed at 0.512418.
3. `NB-009` completed the 40-epoch seed-33 confirmation after a safe resume.
   Its validation-selected epoch-37 checkpoint reached reported
   subject-aggregated Top-5 of 0.1097500 after 22,520 updates. Both it and
   NB-006 use the same 200-image test gallery; `_size=250` is the callback's
   requested retrieval cap, which falls back to the 200 available labels. This
   is a valid one-seed exposure comparison; retain `investigate` until repeated.
4. For future model ideas, use the same two-stage approach: a short low-RAM
   screen followed by a full-validation confirmation before multi-seed work.
5. If curves remain flat, check learning mechanics and target alignment before
   spending on another architecture. Replicate promising settings on seeds 34
   and 35; a single-seed diagnostic remains `investigate`.
6. Establish a fresh EEGNet baseline with joint participant/image holdout before
   any claim about sealed transfer. NB-017 completed the five-epoch screen with
   only a small validation-rank rise (0.4940 to 0.5063), but earlier EEGNet
   curves improved most from epochs 10 to 20. NB-018 completed the fresh
   30-epoch schedule, reaching validation rank 0.5621660 at epoch 29. Its
   public test partition remains reserved. NB-019 evaluated that selected
   checkpoint against the full 200-image validation gallery only, reaching
   5.7500% subject-aggregated Top-5 (2.5% random reference). The batch
   validation rank is not itself a final full-gallery transfer score. NB-020
   and its corresponding NB-021 retrieval evaluation reproduced the signal at
   5.5000% Top-5 for model seed 34, close to NB-019 seed 33's 5.7500%. NB-023
   completed seed 35 at 6.2500%, freezing a three-seed strict baseline. NB-025
   rejected the tested 5% training-only whole-channel zero-mask recipe (5.50%
   versus its paired no-mask 5.75%). NB-027 measured the unchanged baseline
   on a second predeclared strict participant/image split at 4.750% Top-5.
   NB-028/NB-029 completed its exact-manifest model-seed-34 repetition at
   5.750% Top-5. NB-030/NB-031 then ran the controlled pre-stimulus zero-mask
   ablation on the first strict split, reaching 6.25% Top-5 versus its paired
   5.75% baseline. NB-032/NB-033 completed the second-split replication at
   7.00% Top-5 versus paired NB-027's 4.75% (+2.25 points). NB-038/NB-039
   repeated the exact mask on that second manifest with model seed 34 and
   reached 7.00% versus paired unmasked NB-029's 5.75% (+1.25 points).
   Promote the exact 24/120 post-preprocessing mask as a fixed strict EEGNet
   comparison component: all three paired comparisons are positive across two
   strict splits and two model seeds. Do not tune mask variants. NB-034 through NB-037 then tested an
   explicit short-window ATCNet recipe. Although its batch-rank proxy reached
   0.5841157, NB-037's strict full-gallery validation Top-5 was 5.50%, below
   paired masked EEGNet NB-031's 6.25%. Reject that ATCNet recipe without more
   tuning. NB-040 is the technical smoke test for the next distinct factor:
   training-only source-side participant invariance via a gradient-reversal
   adversary. It must not use held-out identities at validation/inference or
   retain cross-prediction state.

After these diagnostics, compare one modeling change at a time:

1. **High-upside track:** a contract-compatible stronger spatial-temporal EEG
   representation plus source-side
   subject-invariant training. Do not assume a test-time subject-alignment
   algorithm is legal: Track 1 batches can mix participants and state cannot
   persist across prediction calls. NB-034--NB-037 completed the first ATCNet
   branch. The explicit architecture was technically viable but its 5.50%
   full-gallery result does not justify replication. Revisit stronger encoders
   only with a materially different, predeclared hypothesis; do not silently
   retune the rejected configuration.
2. Broader permitted public-data pretraining only where the complete
   provenance and reproducible inference path are retained.
3. A small ensemble only if component models make different errors and the
   combined model stays within the inference budget.

Park REVE for now. NB-016's selective final-block fine-tuning increased its
validation rank only from 0.5130809 to 0.5146240, below its predeclared
0.5160809 gate. That is not enough evidence to spend more runs on this shared
public split.

Hold the dataset, split, seed list, metric, and training budget fixed whenever
possible. A result that changes all of those at once is a new baseline, not a
useful comparison.

## Direction 4 — validate for the real generalization problem

Prefer full-set, subject-aggregated retrieval results over training loss or
batch-only metrics. The main internal metric is:

```text
test/full_retrieval/top5_acc_subject-agg
```

Warm-up scores are valuable for checking the submission contract, but should
not become the only model-selection signal because the sealed cohort differs
in both participants and acquisition hardware.

The existing matched-data split shares all 20 participants across train,
validation and test. Validation also shares the training images. Subject
aggregation averages repetitions; it does not imply participant holdout.
The new transfer protocol must predeclare disjoint participant groups and
separate validation/test image sets, persist their manifests, and use
full-gallery validation metrics for promotion. NB-018 uses batch validation
rank only to screen whether the stricter baseline is learning at all; a later
full-gallery validator is required before any transfer claim. Models trained on all 20
participants cannot serve as unseen-participant baselines.

## Direction 5 — preserve reproducibility from the first real run

Every promoted model must have:

- a retained checkpoint;
- the exact project and competition-kit commits;
- a human-authored and resolved configuration;
- persisted learning curves, actual optimizer updates and training exposure;
- reconciled callback-selected checkpoint provenance (score, state, event and
  checksum);
- exact split/gallery manifests and installed package/source provenance;
- declared datasets and an approximate compute estimate;
- results across comparable seeds; and
- a tested submission package.

This is part of competitive quality, not paperwork: top submissions can be
audited and replayed.

## Current position

Historical evidence: EEGNet runs on `Xu2024Alljoined` completed for seeds 33,
34, and 35, with subject-aggregated Top-5 scores from about 2.8% to 4.3%.
Their checkpoints were deleted, so they are references rather than reusable
models.

The reproducible mechanics baseline (`NB-001`) and 63-channel warm-up package
baseline (`NB-004`) are complete. `NB-004` passed an official local package
replay.

The matched 32-channel EEGNet baseline is complete across three predeclared
seeds. `NB-002`, `NB-003`, and `NB-005` reached subject-aggregated Top-5
accuracies of 0.0270000007, 0.0264999997, and 0.0302499998. Their mean is
0.0279166667, sample standard deviation is 0.0020361318, and range is
0.0037500001. The mean is only modestly above the 200-candidate random
reference of 0.025 (corrected by the 2026-10-25 artifact audit).

Retain this three-seed series as a low-exposure, seen-participant comparison
reference. NB-006 completed its instrumented seed-33 control: its curves show a
modest validation-rank rise to 0.508775, at 2,280 updates and 0.137 dataset-pass
equivalents. NB-007 rejected multi-worker loading under the available CPU RAM.
NB-008 passed its validation-only exposure gate at 0.512418, exceeding the
predeclared 0.508775 threshold. NB-009 then completed its full 40-epoch,
ten-window-hours-per-epoch, zero-worker seed-33 confirmation, selecting epoch
37 on validation rank around 0.5795. It reported 0.1097500 subject-aggregated
Top-5 on the same 200-image gallery as NB-006; the `_size=250` metric suffix is
a requested cap, not the actual gallery count. Preserve it as strong
high-exposure evidence; its one-seed status still requires replication before
promotion. NB-010 verified local REVE readiness and NB-011 narrowly passed
its five-epoch validation-only gate at 0.513081, but NB-012's full frozen-REVE
confirmation reached 0.0450000 Top-5 compared with NB-009's 0.1097500 on the
same 200-image gallery. NB-013 then closely replicated the high-exposure
EEGNet result at 0.1040000 Top-5 on model seed 34. Reject frozen REVE linear
probing. NB-014 completed its fresh, low-learning-rate continuation gate and
made only a `0.0005659` validation-rank gain, below its predeclared `0.001`
margin; reject that recipe without inspecting test. NB-015 completed the
high-exposure EEGNet seed-35 replication at 13.1500% Top-5. Across seeds
33/34/35, this recipe averages 11.5083% with 1.4505 percentage points sample
SD, so freeze it as the comparison baseline. NB-016 completed its selective
REVE fine-tuning gate: only REVE's final transformer block and retrieval head
trained, while 21/22 pretrained blocks remained frozen. Its final validation
rank was 0.5146240, below the predeclared 0.5160809 threshold, so reject and
park the REVE branch. NB-017 completed the five-epoch EEGNet screen with a
persisted joint participant/image holdout. Its weak early curve was
underpowered rather than a transfer verdict. NB-018 then completed a fresh
30-epoch schedule with validation rank 0.5621660 at its selected epoch 29.
NB-019, NB-021, and NB-023 completed no-training full 200-image
validation-gallery retrieval passes, never the reserved test loader, reaching
5.7500%, 5.5000%, and 6.2500% subject-aggregated Top-5 for model seeds 33, 34,
and 35. Their mean is 5.8333% with 0.3819 percentage-point sample SD, but all
three use one fixed two-participant validation partition. NB-024 now tests a
single hypothesis: independently zero each of 32 channels with probability
0.05 after preprocessing during training only, while keeping the manifest,
optimizer, model dropout, exposure, and checkpoint-selection policy fixed.
It received the same separate validation-only full-gallery evaluation but
reached 5.50%, below the paired no-mask 5.75%, so this 5% zero-mask recipe is
rejected without further seed runs. NB-027 established the unchanged baseline
on a predeclared additional development-participant split at 4.75% Top-5.
NB-028 and NB-029 then held that exact manifest fixed and changed only the
model seed to 34, reaching 5.75% Top-5. The second split's two-seed mean is
5.25%; the first split's three-seed mean is 5.83%. This difference is
descriptive, not evidence that one split is intrinsically harder. NB-030/031
then tested whether leading pre-stimulus samples impair transfer while keeping
the same 120-sample input and every other strict seed-33 setting fixed. Its
validation-only full-gallery score was 6.25%, versus NB-019's paired 5.75%; it
is a one-split signal, not a conclusion. NB-032 completed the second-split
training replication after a safe resume, and NB-033 measured its exact
selected checkpoint at 7.00% Top-5 versus paired NB-027's 4.75%. NB-038/NB-039
then repeated the exact setup with model seed 34, reaching 7.00% versus paired
unmasked NB-029's 5.75%. The fixed 24/120 post-preprocessing mask is therefore
promoted as a strict EEGNet comparison component, with no further mask-only
tuning. NB-040 begins a separate source-side participant-invariance branch
while holding that component fixed. The reserved test partitions stay untouched.
See [the audit](audits/matched-baseline-2026-10-25.md).

NB-006 launch preparation exposed a Windows path-length failure before training,
subsequently corrected with compact artifact paths and direct Python logging.
Its record remains the detailed source for its completed metrics and resume
provenance.

## Active decision after NB-046

NB-041/NB-042 rejected the tested source-side gradient-reversal participant
adversary (6.00% versus the paired 7.00% masked EEGNet baseline). NB-043/NB-044
then rejected the fixed-temperature multi-positive InfoNCE objective (5.00%
versus 7.00%). These outcomes reject the exact recipes, not source transfer or
contrastive learning in general, but neither branch merits local hyperparameter
tuning now.

NB-045 rejected the fixed equal normalized two-checkpoint ensemble: its 6.50%
full-gallery Top-5 is below each retained masked EEGNet component's 7.00%.
Retain the individual EEGNet checkpoints; do not search ensemble weights on the
same validation split.

NB-046 then established BENDR mechanics, not quality: its pretrained 256 Hz
input path, 32→19 learned channel adapter, one real update, and full-state
checkpoint all worked. Only 10 of BENDR's 19 target channels are directly
identity-initialized from the Xu2025 montage; the other nine are learned. This
limits interpretation of a frozen linear probe but does not invalidate BENDR.

NB-047 was the first controlled BENDR-LoRA quality-training test: it held the strict NB-026
manifest fixed, preserve the elapsed 0.2-second post-preprocessing pre-stimulus
mask at BENDR's 256 Hz resolution (51/256 samples), and train the channel
adapter, retrieval head, and rank-4 LoRA adapters in BENDR contextualizer
self-attention. It diverged at the `5e-4` LoRA schedule's peak: loss became
non-finite from epoch 2 onward and patience stopped it at epoch 10. Its finite
epoch-0 snapshot is not a quality result and receives no retrieval evaluation.

NB-048 held the same scientific configuration fixed but reduced both AdamW LR
and OneCycle `max_lr` to BENDR's preset `1e-5`, with an immediate non-finite
loss abort. It completed all 30 epochs with finite values and selected its
epoch-27 proxy state (0.5070804), establishing numerical stability only.
NB-049 then measured that exact checkpoint with validation-only 200-image
full-gallery retrieval and reached 2.75% Top-5, versus the paired masked
EEGNet's 7.00%. Reject this exact BENDR adapter/LoRA recipe without a second
strict-split replication; this is not a general rejection of pretrained EEG
representations.

The next operational branch is NB-050: a fresh, submission-compatible
63-channel Gifford2022Large EEGNet training run. It holds NB-004's model,
data contract, seed, zero-worker policy, and 40 epochs fixed while changing
only exposure from one to ten data-window-hours per epoch. It will retain a
full-state resume checkpoint and selected model, then require a separate
official local submission-package replay before any upload. This tests whether
the high-exposure idea behind NB-015 can improve the actual 63-channel
submission branch; it makes no claim that scores transfer between datasets.

NB-050 completed after a safe late-epoch resume and reached 13.60% public
subject-aggregated Top-5, up from NB-004's 3.50% under the same 63-channel
contract. This validates high exposure as a strong single-seed submission
candidate improvement. The next gate is not another training tweak: package
the exact physical epoch-38 `best.ckpt`, run the official local submission
replay, and upload only if that replay passes. Keep the 32-channel research
branch and 63-channel submission branch explicitly separate.

NB-052, NB-054, and NB-056 promote the exact stateless normalization-before-
24/120-mask recipe as the strict EEGNet comparison component. Its full-gallery
Top-5 gains over paired masked baselines are +0.75 points (second split,
seed 34), +1.50 points (first split, seed 33), and +1.00 point (fully matched
second split, seed 33). The strict recipe is now supported by three positive
paired development comparisons across two participant/image splits and seeds
33/34; no reserved test data was used.

NB-057 completed the distinct 63-channel, submission-compatible
Gifford2022Large portability test. Holding NB-050's 40-epoch, ten-window-hour,
seed-33 contract fixed, the normalization-then-24/120-mask recipe reached
16.15% public subject-aggregated Top-5 versus NB-050's 13.60% (+2.55 points).
This is the strongest current submission candidate, but is one seed and one
public split; it is not a strict-Xu2025 comparison. After the current strict
NB-058/NB-059 sequence, replicate the same 63-channel recipe with model/data
seed 34 before treating it as a robust submission-branch improvement. Package
the exact physical tested checkpoint and run official local replay before any
upload. The two branches remain separate in reporting.

The agreed next strict-branch test is NB-058/NB-059:
born-again EEGNet self-distillation. NB-058 will hold NB-055's second strict
manifest, seed-33 model/data order, 30-epoch ten-window-hour budget, zero-worker
profile, and normalization-then-24/120-mask input recipe fixed. It trains a
fresh student with the ordinary fixed-DINOv2 retrieval loss plus a fixed,
training-only KL term from a frozen NB-055 teacher. NB-059 will judge the
selected student using the existing validation-only 200-image full-gallery
retrieval, with NB-056's matched 8.00% Top-5 as the comparator. Teacher and
student use the same transformed EEG input during training; only the student
is retained for inference, and no identity or cross-window state is introduced.
This is an `investigate` one-seed objective change, not a promotion gate.
See `docs/35-teacher-student-distillation-decision.md` for the exact proposed
loss, provenance, resume, and evaluation requirements.

NB-058/NB-059 rejected the first frozen-NB-055 teacher recipe at 7.50%
strict Top-5 versus NB-056's 8.00%. Its coefficient 0.25 made the teacher
term negligible relative to retrieval loss, so this is not a general
distillation rejection. NB-060 then predeclared weight 1,000 (about a 2% loss
contribution) for paired seed-34 strict student tests. NB-061/NB-062 reached
8.75% subject-aggregated full-gallery Top-5 versus NB-052's matched 7.75%
(+1.00 point) on the second split. NB-063/NB-064 then created the necessary
seed-34 first-split no-teacher control (6.00%), and NB-065/NB-066 reached
6.50% with the exact frozen NB-053 teacher (+0.50 point). Inverse normalized
mean rank rose in both comparisons.

Promote this *fixed* cross-seed distillation recipe as a strict EEGNet research
component: training-only frozen teacher, batch-target KL, weight 1,000, and
temperature 0.07, atop normalization then the 24/120 mask. This is not a
sealed-test claim and does not license tuning the coefficient on any
development split. The third predeclared development cell completed the gate:
NB-071 reached 7.50% versus NB-070's 6.50% (+1.00 point). Together with
NB-062 (+1.00) and NB-066 (+0.50), the fixed recipe is positive on all three
paired development comparisons.

NB-072 completed the fresh seed-34 normalized-and-masked 63-channel control at
15.70% public subject-aggregated Top-5. NB-073 then tested frozen NB-057
seed-33 supervision with the fixed strict-branch KL recipe and reached 15.35%.
Reject fixed teacher distillation for this submission branch: do not tune its
coefficient or package it for upload. The strict Xu2025 evidence remains
separate; a gain there did not transfer to this distinct public-data domain.

NB-074/NB-075 completed the checkpoint-selection comparison on a fourth
predeclared strict split. All 30 epoch-aligned candidates were retained. Batch
rank selected epoch 26 / step 15,201 and reached 13.75% subject-aggregated
Top-5 on the held-out test gallery, whereas full-gallery validation Top-5
selected step 6,193 and reached 7.50%. Reject replacing batch-rank selection
with the tested full-gallery rule; do not tune cadence or tie-breaking from
this split.

NB-076/NB-077 completed the fifth strict participant/image validation-cell
replication without accessing its reserved test partition. The frozen
normalized-and-masked EEGNet baseline selected epoch 27 / step 15,764 by batch
rank and reached 5.00% subject-aggregated full-gallery Top-5 (2.5% random) on
participants `/13` and `/20` with 200 unseen images. Across the five independent
baseline cells, full-gallery Top-5 is 7.75%, 7.75%, 6.50%, 4.25%, and 5.00%
(mean 6.25%). This confirms a real but variable strict-transfer signal; it is
not enough progress to change or tune the frozen baseline. Future modeling
ideas must be predeclared and judged against this multi-cell reference.

NB-078 trained the frozen recipe with one extra participant (19 training
participants, same fifth validation cell) and reached 4.50% subject-aggregated
full-gallery Top-5 versus NB-077's paired 5.00%: no measurable effect from more
Xu2025 participants. It was packaged as a 32-channel Codabench candidate
(`NB-078-seed34.zip`). The next predeclared idea is NB-079 (draft): broader
public-data pretraining with a channel-mapping and image-leakage audit first,
judged over two strict cells with a +1.5 point mean threshold. The sealed phase
(Nov 5-21) is open. NB-078-seed34.zip passed the light contract replay and was
submitted on 2026-11-06 and scored 0.000112 on the sealed leaderboard (rank 40th,
second last; units and gallery size not yet known). Open questions: sealed channel
order, sealed gallery size, and whether normalization/mask help on sealed data;
see NB-078.md. An earlier package's upload
failed for an unexplained reason (organizers asked).

## Position after the large-gallery audit (2026-11-07)

The sealed score of 0.000112 is at chance for a gallery of tens of thousands
of images; the organizer's own sealed baselines are 0.000269 and 0.000328.
A 50% Top-5 is not attainable on this metric; the goal is several times the
organizer baselines. A large-gallery development metric now exists
(`scripts/large_gallery_eval.py`, `docs/36-large-gallery-evaluation.md`):
NB-076 reaches 0.125% subject-aggregated Top-5 on 16,740 images (about four
times chance, inverse normalized rank 0.64). Four predeclared levers were
measured against it on cell 5 and none helped: gallery-negative InfoNCE
(NB-080, equal within noise), output centering (hurts; predictions carry no
mean component), frozen REVE plus ridge (RV-001, at chance), and
seed/recipe ensembles (+0.004 inverse normalized rank, no Top-5 change).
Judge every future candidate on the large-gallery metric. The next cheap,
zero-risk step is sealed-specific hardening of the submission wrapper
(channel-name permutation, common average reference) and a constant-model
upload to measure the sealed chance floor.
Update (2026-11-07, later): channel-order sensitivity tests explain the
sealed chance score. NB-076 evaluated with channels in alphabetical order is
at chance (7 hits, inverse normalized rank 0.514); a random order keeps only
20% of the signal; a common average reference changes nothing in rank
metrics. The wrapper now permutes by channel name. Upload order: the
hardened NB-078 package first (isolates the channel-order effect with
identical weights), then the constant floor package.
Sealed confirmation (2026-11-08): the channel-name package scored 0.00032
(2.9x the first upload, equal to the organizer's best baseline). The
development metric now predicts the sealed regime. Next: upload the constant
floor package to fix chance, then pursue stronger large-gallery retrieval
(broader public-data pretraining per NB-079, longer exposure, and
channel-robust training) judged only on `large_gallery_eval.py`.

## Position after NB-082 (2026-11-08)

Two levers moved the large-gallery metric: training exposure (NB-081, three
passes: inverse normalized rank 0.641 to 0.673, Top-5 unchanged) and
capacity (NB-082, wide EEGNet F1=32/D=4/F2=128: Top-5 42 to 82 hits,
inverse normalized rank 0.704). The NB-082 recipe is the strict baseline and
the sealed candidate (`submission/NB-082-seed34-wide.zip`). NB-083 retrains
it with one more participant for the final package. After that, the
remaining levers in order are: wider or deeper variants on the same budget
(one change at a time), a second model seed for an ensemble judged on the
large gallery, and broader public-data pretraining (NB-079). The leader sits
at 0.001123 sealed; the NB-082 recipe is expected near 0.0006.
Update (2026-11-08): NB-083 (NB-082 recipe plus one participant) matched
NB-082 within noise (72 versus 82 hits, identical rank metrics) and is the
final-model upload candidate. Next is NB-084, doubling width again to test
whether capacity is saturated; then a wide-model seed ensemble or
public-data pretraining.
Update (2026-11-08): NB-084 (F1=64, F2=256, 1.26M parameters) reached 93
hits and inverse normalized rank 0.710, a small consistent gain below the
predeclared promotion bar. Width is saturating; NB-083 stays the upload
candidate. Next is a wide-model seed ensemble judged on the large gallery
(NB-082 + NB-084 averaging as a free first check), then public-data
pretraining.
Update (2026-11-08): the NB-082 + NB-084 average scored 79 hits and inverse
normalized rank 0.704 (no gain; the models agree at cosine 0.87). Seed
ensembling is deprioritized; public-data pretraining (NB-079) is next.
Update (2026-11-08): NB-079 is prepared. Xu2025's images are the THINGS-EEG2
set, so Gifford2022Large gives 10 more participants on the same images, with
all 32 Xu2025 electrodes present by name. Stage A (NB-079P) pretrains the
NB-084 network there with cell-5 held-out images removed; stage B (NB-079)
fine-tunes NB-084 from it. Judged against LG-084 (promote at about 112 hits
or +0.01 inverse normalized rank).
Update (2026-11-09): NB-079 (NB-084 fine-tuned from Gifford pretraining)
reached 98 hits and inverse normalized rank 0.717 against NB-084's 93 and
0.710, below the predeclared promotion bar. It is recorded as no gain and
not packaged; NB-083 stays the upload candidate.
Update (2026-11-09): NB-083 scored 0.000457 sealed (rank 63rd), 1.43 times
the previous 0.00032 and about 41% of the leader's 0.001123.
Update (2026-11-09): next is NB-085, the final model of the NB-079 recipe
(17 training participants, Gifford-pretrained start). It is a deliberate
exception to NB-079's no-gain result, because NB-079 has the best development
numbers and uploads remain before 2026-11-21. Its expected sealed score is
about 0.0005 to 0.00055, so it will not close the gap to the leader
(0.001123). Width, seed averaging and sequential pretraining have each
given little or nothing beyond NB-082. Training on Xu2025 and Gifford
together is the main untested idea; it has no run or decision rule yet.
Update (2026-11-10): NB-085 reached 85 hits and inverse normalized rank
0.713 (NB-079: 98 and 0.717), within noise, so it passes its upload rule.
The user chose to keep improving before uploading. The 200-image validation
proxy is flat within ±0.003 from epoch 25 to 89 in both NB-079 and NB-085,
so the selected epoch is effectively random on the plateau.
Update (2026-11-10): NB-086 averaged the weights of epochs 30-89. NB-079's
average reached 99 hits and 0.718, no gain over its selected epoch (98 and
0.717). NB-085's average reached 98 hits against 85 for its selected epoch,
so averaging removes the selection noise but does not raise the recipe's
ceiling. The NB-085 average is the recommended upload form of the recipe.
The remaining untested lever is joint Xu2025 + Gifford training.
Update (2026-11-10): NB-087 tested it: fine-tuning from NB-079P on Xu2025
plus the Gifford training cell (26 participants, Xu2025 about 62% of
windows). Its epoch 30-89 average reached 73 hits and 0.696 against
NB-079's 99 and 0.718, below both reject thresholds; the selected epoch
agrees (70, 0.698). Gifford helps as pretraining but hurts as co-training,
most likely by diluting Xu2025 headset fitting. Rejected; the NB-085
average stays the held upload candidate.
Update (2026-11-10, after NB-087):

- **Scale of the gap:** the sealed leader (0.001123) corresponds to roughly
  190 large-gallery hits (range 130-250; anchors in
  `experiments/configs/NB-088.md`), about twice our best. Single levers worth
  5-10 hits cannot close it.
- **Measurement:** re-scoring saved evaluations shows Top-100 hits
  (relative noise about 3%) and inverse normalized rank resolve differences
  Top-5 cannot, and rank models the same way.
- **The ranking rule** keeps the best of the last five sealed uploads.
- **Plan:** NB-088 stacks augmentation and DINOv2 soft targets, with NB-089
  as the soft-only arm. NB-090 measures the within-participant ceiling to
  decide between transfer work and signal work. LG-091 adds two
  participants and tests prediction-time shift averaging.

Update (2026-11-11/12, NB-088 to NB-093):

- **Stacked soft targets and augmentation (NB-088):** rejected. Top-100 −132
  and invNR −0.0043 against the NB-079 average on four participants.
- **Ceiling (NB-090):** with the evaluated participants' own data on other
  images, Top-100 is only ×1.07. The problem is **signal-limited**, so work
  on more participants or invariance is dropped
  (`experiments/configs/NB-088.md`).
- **Learning rate (NB-093):** max rate 3e-4 instead of 1e-4 clears the bar:
  Top-100 +93 [+27, +158], invNR +0.0013, Top-5 233 vs 214. It is the new
  baseline recipe.
- **Input averaging (D1):** feeding a single-trial model the averaged
  repeats is much worse than averaging its outputs.
- **Next:** NB-092 (repetition-averaging training on top of NB-093), then a
  higher learning rate (NB-095). Plan and rules are in
  `experiments/configs/NB-092.md`.

Update (2026-11-12, NB-092):

- **Repetition averaging (NB-092, on NB-093's rate):** Top-100 +90
  [+11, +169] and Top-5 +14 against LG-093, but invNR +0.0006
  [−0.0001, +0.0012] includes zero, and three of four participants lose a
  little invNR. Provisional gain, kept in the recipe.
- **Next:** NB-095, max learning rate 6e-4 on top of NB-092
  (`scripts/run_nb095.py`), judged against LG-093.

Update (2026-11-13, NB-095):

- **Learning rate 6e-4 (NB-095, on NB-092):** no gain against LG-093
  (Top-100 +67 [−15, +148], invNR +0.0002 [−0.0005, +0.0009]) and a tie
  with LG-092 (invNR −0.0004 [−0.0008, −0.0001]). The rate settles at
  **3e-4**; **NB-092 is the best recipe**.
- **Next:** NB-094, batch 256 with 6e-4 (sqrt-scaled) on NB-092's recipe,
  judged against LG-092. Then the 19-participant final model of the best
  recipe by 11-16, package and replay test.

Update (2026-11-13, NB-094 and ENS-001):

- **Batch 256 (NB-094, on NB-092):** ties NB-092 (Top-100 +54 [−13, +121],
  invNR −0.0000); about 20% faster, so it is the base for later runs.
- **Prediction ensembles (ENS-001):** up to +0.0023 invNR but no Top-k gain;
  not adopted. Ensembling smooths overall rank, not the top of the ranking.
- **No rush to the final model** (the user's call). **Next:** NB-096,
  repetition-averaging probability 0.8 on NB-094's recipe, judged against
  LG-094. If it fails, the input window and sampling rate (250 Hz, 0–1 s)
  is the remaining larger lever.

Update (2026-11-13, NB-096):

- **Averaging probability 0.8 (NB-096, on NB-094):** worse overall
  (invNR −0.0021 [−0.0025, −0.0017], every Top-k lower). Too few single
  trials; p stays 0.5.
- **Position:** best recipe is NB-092 / NB-094 (equivalent). Learning rate,
  batch size, averaging probability and ensembles are settled; recipe-level
  tuning is exhausted. The user will try a different approach next; the
  final model is not being rushed.

Update (2026-11-13, HO-001 held-out-image audit):

- **Finding:** the large-gallery metric queries 16,340 training images and
  400 held-out ones. On the 200 held-out test images (4-repeat groups, four
  participants), nothing since NB-079 improved retrieval: learning rate
  3e-4 ties (Top-100 +9 [−34, +52]), repetition averaging lowers invNR
  (−0.0054 [−0.0091, −0.0017]), and NB-094 against the NB-079 average is
  Top-100 +13 [−56, +81], invNR −0.0049. Gifford pretraining is real there
  (Top-100 +85 [+40, +131]). The recent gains were image memorization.
- **Metric:** decisions now use `scripts/lg_heldout.py`, set
  `test_held_4rep`, paired with images resampled. It resolves about ±10% at
  Top-100.
- **Recipe:** the base returns to **NB-079**. The NB-085 average stays the
  upload candidate; no final model of NB-092/NB-094.
- **NB-090's "signal-limited" reading** was made on the old metric with the
  same encoder, so it is not evidence that the EEG holds no more.
- **Next, in order:** NB-097 (EEGNet with 15 time bins instead of 3 at the
  final layer; launcher written, not smoke-tested), HO-002 (held-out score
  along NB-079's training, no training needed), D2 (raw-EEG ridge
  reference), a regression term in the loss, another encoder family, more
  distinct images for pretraining.
- **Where to read:** `docs/37-held-out-image-audit-and-next-directions.md`
  for the reasoning, `experiments/configs/NB-097.md` for rules and commands.

Update (2026-11-13, NB-097 finer time bins):

- **Result:** rejected. NB-097 (EEGNet `pool2_kernel_size=2`, 15 bins of
  67 ms at the final layer, random initialization) against NB-084 on
  `test_held_4rep`: selected epoch Top-100 −2 [−108, +92], invNR −0.0083
  [−0.0135, −0.0026]; epoch 30–89 average Top-100 +12 [−79, +100], invNR
  −0.0035. Seen-image invNR is lower too. Time resolution at the final
  layer is not the limit; NB-098 is dropped.
- **Next:** HO-002 (held-out score along NB-079's epochs, no training),
  then D2 (raw-EEG ridge reference).

Update (2026-11-14, HO-002 held-out retrieval along training):

- **Result:** no early peak. On `test_held_4rep`, NB-079 at epochs 10, 20
  and 30 is about 100 Top-100 hits below its epoch 30–89 average; epochs
  60 and 90 tie with it (epoch 90 Top-100 +9 [−10, +27], invNR +0.0008).
  Held-out retrieval rises with training just as training-image retrieval
  does, so the schedule and averaging window stay.
- **Next:** D2 (raw-EEG ridge reference).

Update (2026-11-14, D2 raw-EEG ridge reference):

- **Result:** a closed-form ridge from the normalized, masked window
  (3,072 values) to the target, fitted on all 1.06M training windows, is at
  the no-EEG floor: held-out Top-5 0, Top-20 1, invNR 0.588 against 0.578
  for a constant mean-target predictor. The network (NB-084 invNR 0.732)
  adds far more than a linear read-out, so the encoder remains a lever.
- **Metric caveat:** the 200 held-out test images lie near the mean target
  (constant-predictor invNR 0.578, about 240 Top-100 hits), so `test_held`
  "× chance" figures overstate and its Top-100 moves in clumps of about 80.
  Paired comparisons stand; weight invNR over Top-100.

Update (2026-11-14, NB-100 dropout 0.5):

- **Result:** rejected. Against the NB-079 average on `test_held_4rep`:
  Top-100 −18 [−48, +13], invNR −0.0035 [−0.0054, −0.0016], Top-5 equal.
  Seen-image Top-100 fell by 118, so dropout did cut memorization, but
  held-out retrieval fell with it. Regularizing the network harder is not
  the lever; dropout stays 0.25.

Update (2026-11-14, next direction: more distinct images, NB-101):

- Every change since NB-079 except Gifford pretraining failed on new images,
  and D2 shows the network does the work. Next bet: pretraining on more
  distinct images. NB-101 adds THINGS-EEG1 (50 participants, 22,248 THINGS
  images) to Gifford in stage A (NB-101P), then the NB-079 recipe on top.
- Leakage: THINGS-EEG2 test concepts removed entirely; cell-5 validation
  images removed. A gate stops the run if fewer than 3,000 images are new.
- Files written, nothing run: `scripts/prepare_nb101.py`,
  `scripts/things1_study.py`, `scripts/run_nb101p.py`, `scripts/run_nb101.py`.
  Rules and commands: `experiments/configs/NB-101.md`.

Update (2026-11-16, NB-101 THINGS-EEG1 pretraining):

- **Result:** rejected. NB-101 average vs NB-079 average on `test_held_4rep`:
  invNR −0.0031 [−0.0055, −0.0005], Top-100 −47 [−86, −7], Top-5 +5
  [−8, +20].
- THINGS-EEG1 added only 3,480 new images (+21%); 16,340 of its kept images
  are Xu2025 training images. Its 1.03 M single-presentation 10 Hz trials
  outnumbered Gifford's 0.66 M, and stage-A monitoring was worse than
  NB-079P (invNR 0.709 vs 0.809). Gifford-only pretraining (NB-079P) stays.
- Event-to-EEG time alignment of the converted data was not verified.

Update (2026-11-16, ENS-002 ensembles on held-out images):

- **Result:** no clear. NB-079 + NB-101 ties; adding NB-084 hurts; all 11
  models on the split raise held-out invNR (+0.0033 [+0.0013, +0.0055]) but
  Top-5 is 2 lower. Averaging many models smooths ranks without lifting
  Top-5, and an 11-member upload is impractical. Not pursued.

Open decision (2026-11-16, for the user on 2026-11-17):

- Base recipe stays NB-079 (Gifford pretraining), judged as its epoch 30–89
  average. Held upload candidate: NB-085 average (17-participant NB-079
  recipe). Uploaded so far: NB-083 (sealed 0.000457). Phase ends 2026-11-21
  AoE; one upload per day; best of the last five counts.
- Options: (a) upload the NB-085 average (no new work); (b) direction 4, a
  loss that does not depend on the training catalogue (about a day);
  (c) direction 5, a different encoder family (a day or more);
  (d) Alljoined-1 pretraining, a different image set (a day or more of
  preparation). Closed since 2026-11-13: finer time bins (NB-097), dropout
  (NB-100), THINGS-EEG1 pretraining (NB-101), ensembles (ENS-002).

Update (2026-11-19, screens after ENS-002):

- Judged on held-out invNR, both full gallery and T200 (held-out queries
  ranked against the 200 held-out test images only; the closest analogue to
  the sealed gallery, which holds no training images). Seed noise is about
  ±0.002 (NB-110).
- Rejected or no gain: NB-102 EEGConformer, NB-103 self-distillation, NB-104
  dropout 0, BN-001 test-time batchnorm, NB-105–108 wider EEGNet with Gifford
  pretraining (width saturates at F1=128), NB-109 centered-cosine regression
  aux, NB-111 concept-blended targets, PP-001/PP-002 post-processing (full
  gallery and T200 can move in opposite directions), ENS-003/ENS-006 ensembles.
- E11 (11-model per-window ensemble) is best: vs NB-079 avg full +0.0033,
  T200 +0.0055. The user uploaded it on 2026-11-19: sealed Top-5 subject-agg
  0.000618 (1.35× NB-083). One upload slot left.

Update (2026-11-21, literature pass and last checks):

- NB-112 blurred-target augmentation (σ 6, p 0.5): T200 −0.0022, rejected.
- NB-113 depth-0.4 DINOv2 auxiliary head: T200 −0.0004, tie, rejected.
- NB-114 cross-participant batches (32 images × 2 participants + consistency
  0.5): T200 −0.046, full −0.059, rejected. Batch-level validation looked
  normal (~0.600), so it hurts full-gallery ranking specifically.
- PR-001 learned residual prior on E11's predictions: early stopping kept the
  identity in every fold (it memorizes training images); output = E11.
- ENS-008 E11 + NB-102 EEGConformer member: T200 +0.0003, no gain.
- E11 remains the best result; nothing beats it on T200 by > 0.002. The last
  upload slot is held for the user's decision.

Update (2026-11-21, final day: Fable pass 6 review and last options):

- **Deadline is 23:59 UTC today.** `competition_image.yaml:72` ends the
  sealed phase at `2026-11-21 23:59:59`, which Codabench reads as UTC, not
  AoE. The runtime limit is 60 minutes (`execution_time_limit: 3600`), not 80.
- **Use the last slot.** Best of the last five means a fifth upload cannot
  lower the counted score (four are logged; confirm on Codabench). The bar is
  "not clearly worse than E11 and not a near-copy", not "+0.002".
- **Blind spot found:** no model has trained on the 200 Xu2025 `stim_test`
  images. The split discards training participants × test images, and the
  FAQ allows training on them. These are 200 new concepts on the same headset,
  with about 81 repeats each. The only test of "more distinct images"
  (NB-101, THINGS-EEG1) was confounded by a different paradigm.
- **Option 1, NB-115 (recommended).**
  - **V gate:** the NB-079 recipe plus training participants × half the test
    images, capped at 20 repeats. Scored on the other half against the NB-079
    average and E11. Predeclared no-harm gate: V − NB-079 avg ≥ 0 and
    (E11 + V) − E11 ≥ −0.001.
  - **Final members:** three 17-participant members trained with all 200
    images, added to E11 in one package.
- **Option 2, ENS-009 (no training, fallback):**
  - **E11b:** a disjoint peer ensemble of the 11 cell-5 EEGNets not in E11
    (NB-103 to NB-113).
  - **E22:** E11 + E11b.
  - **Rule:** T200 invNR ≥ E11 − 0.001 and Top-5 not clearly lower; prefer
    E11b.
- **One command runs everything:** `scripts\final_day_chain.ps1`. Rules,
  commands, timing and the upload decision order are in
  `experiments/configs/NB-115.md`.
- **Review findings:**
  - No wrapper bug found.
  - The "sealed cohort shift" (about 4× vs 7–9× chance) is not established,
    because the floor package was never uploaded.
  - A wrapper latency-alignment idea was skipped (low prior).
  - Expected gain is +0–15% sealed. Nothing available closes the 1.8× gap to
    the leader.

Update (2026-11-22, track closed):

- **Last sealed upload:** E11 + NB-115F34/35/36 (also trained on
  `stim_test`) scored 0.000603 vs E11's 0.000618, a tie. All five slots are
  used; the counted score is E11, 0.000618.
- **Final summary and lessons:** `docs/38-track1-final-summary.md`.
