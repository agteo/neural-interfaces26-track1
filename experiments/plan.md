# Track 1 experiment plan

## Operating principle

Optimize for reliable transfer to unseen participants and unseen images, not
for a single favorable score. Change one meaningful factor at a time and use
the experiment ledger to decide what to keep.

## Phase 0 — warm-up readiness

**Goal:** submit one real, valid public-data model before the warm-up closes.

1. Set up the GPU environment and run `scripts/check_environment.py --require-cuda`.
2. Run `NB-001` on `Xu2024Alljoined` to verify the real-data pipeline and
   checkpoint retention. This 64-channel run is an internal baseline, not a
   warm-up-compatible submission.
3. Download and prepare `Gifford2022Large` / THINGS-EEG2.
4. Run `NB-004`: EEGNet, seed 33, on the 63-channel warm-up contract with
   best-checkpoint retention enabled.
5. Record its resolved configuration, Git commit, metrics, duration, and
   checkpoint location in `ledger.csv`.
6. Package the NB-004 checkpoint with the Track 1 submission wrapper.
7. Locally reload and test the package before uploading it to Codabench.

**Exit criterion:** the real 63-channel NB-004 checkpoint successfully loads
through the submission wrapper and one real warm-up submission completes.

## Phase 1 — sealed-proxy baseline

**Goal:** establish a baseline on the public dataset most similar to sealed
evaluation.

1. Start after the NB-004 warm-up package is validated. Download and prepare
   `Xu2025Alljoined`.
2. `NB-002` completed the EEGNet seed-33 baseline.
3. `NB-003` completed the identical seed-34 replication.
4. `NB-005` completed the identical seed-35 replication.
5. The resulting `test/full_retrieval/top5_acc_subject-agg` mean is 0.0279166667
   with sample standard deviation 0.0020361318.

**Phase status:** complete as a low-exposure, seen-participant reference.
NB-006 completed the instrumented seed-33 control; NB-007 rejected four-worker
loading on this low-RAM laptop because it was approximately 46% slower
end-to-end. Before spending on a ten-hour-per-epoch comparison, use the
low-RAM screening protocol below. Both screening and confirmation runs require
explicit exposure accounting; see the 2026-10-25 audit.

**Promotion criterion:** only treat a change as better when it improves the
mean across comparable seeds or meaningfully improves the held-out setting;
do not promote a one-seed gain by itself.

## Phase 2 — controlled model comparisons

Phase 1 has retained checkpoints and repeatable metrics, but only 0.137
dataset passes per run and no persisted curves. Complete NB-006 and the
exposure diagnostic before architecture comparisons. Establish joint
participant/image-held-out evaluation before promoting a transfer model.

| Priority | Comparison | Keep it only if |
|---|---|---|
| Prerequisite | NB-006 instrumented control, then seed-33 exposure comparison | curves and actual exposure support an interpretable budget decision |
| Prerequisite | fresh EEGNet participant/image-held-out baseline | manifests verify disjoint participant groups and held-out image sets |
| 1 | NB-038/NB-039 masked EEGNet seed-34 replication and retrieval | completed; 7.00% Top-5, +1.25 points over paired NB-029. The fixed 24/120 mask is promoted across three positive paired comparisons. |
| 2 | NB-040 source-side participant-invariance technical smoke | completed: source-only adversary, stateless validation/inference, and full-state resume passed; its 3-epoch rank is not a quality result |
| 3 | NB-076/NB-077 fifth strict-split baseline replication | completed: frozen batch-rank-selected baseline reached 5.00% Top-5 on a fifth 200-image held-participant cell, above 2.5% chance but reinforcing material between-cell variability; do not tune baseline from it |
| 3b | NB-078 final-model (19 train participants) + packaging | completed: 4.50% vs paired 5.00%; no measurable effect; `NB-078-seed34.zip` is the 32-channel sealed candidate |
| 3c | large-gallery metric (LG-076/078/080), NB-080 gallery InfoNCE, RV-001 frozen REVE ridge, centering, ensembles | completed 2026-11-07: metric adopted (`docs/36`); NB-080, centering, REVE and ensembles all rejected on it |
| 3d | NB-081 three-pass budget, NB-082 wide EEGNet | completed 2026-11-08: NB-082 doubles large-gallery Top-5 (82 vs 42 hits); promoted recipe and sealed package |
| 3e | NB-083 final model (NB-082 recipe + one participant), package, upload | completed 2026-11-08: 72 hits vs 82 (within noise), rank metrics identical; packaged, replay passed; upload candidate |
| 3f | NB-084 double width again (F1=64, D=4, F2=256), then a wide-model seed ensemble or public-data pretraining | NB-084 completed 2026-11-08: 93 hits vs 82, invNR 0.710 vs 0.704; below the promotion bar, width saturated. NB-082 + NB-084 averaging gave 79 hits (no gain), so the seed ensemble was dropped in favor of public-data pretraining (row 4) |
| 4 | Gifford2022Large pretraining (NB-079P) then NB-084 fine-tuning (NB-079) | completed 2026-11-09: 98 hits vs 93, invNR 0.717 vs 0.710; below the promotion bar, no gain; not packaged |
| 4b | NB-085 final model of the NB-079 recipe (17 participants), package, upload | trained 2026-11-10: 85 hits vs 98, invNR 0.713 vs 0.717 (within noise); passes the upload rule; held unpackaged while the recipe is improved |
| 4c | NB-086 uniform weight average of epochs 30–89 (no training), NB-079 and NB-085 | completed 2026-11-10: NB-079 average 99 hits / 0.718 (no gain vs 98 / 0.717); NB-085 average 98 hits vs selected 85, so averaging removes the epoch-selection lottery; recommended upload form of the recipe |
| 4d | NB-087 fine-tune on Xu2025 + Gifford mixed (26 participants) from NB-079P, judged as its epoch 30–89 average | completed 2026-11-10: average 73 hits / 0.696 vs LG-086A 99 / 0.718; below both reject thresholds; rejected. Gifford helps as pretraining, hurts as co-training; NB-088 not trained |
| 4e | LG-091 four-participant evaluations with prediction-time shift averaging; NB-088 augmentation + DINOv2 soft targets (stack); NB-089 soft targets only; NB-090 within-participant ceiling diagnostic | planned 2026-11-10; code CPU-preflighted; judged on paired Top-100 / invNR bootstrap intervals; rules and commands in `experiments/configs/NB-088.md` |
| 4f | NB-088 rejected; NB-090 signal-limited (×1.07); NB-093 (max lr 3e-4) clears the bar, new baseline; D1 input averaging negative; next NB-092 repetition averaging on NB-093, then NB-095 (lr 6e-4) | 2026-11-12; rules and commands in `experiments/configs/NB-092.md` |
| 4g | NB-092 repetition averaging on NB-093: Top-100 +90 [+11, +169], invNR interval includes zero; provisional gain. NB-095 (lr 6e-4 on NB-092) prepared | 2026-11-12; `experiments/configs/NB-092.md` |
| 4h | NB-095 (lr 6e-4 on NB-092): no gain vs NB-093, tie with NB-092; rate settles at 3e-4, NB-092 best recipe. NB-094 revised onto NB-092 (batch 256, 6e-4), prepared | 2026-11-13; `experiments/configs/NB-092.md` |
| 4i | NB-094 (batch 256, lr 6e-4, on NB-092): tie, faster. ENS-001 prediction ensembles: invNR up, Top-k not; not adopted. NB-096 (averaging probability 0.8 on NB-094) prepared | 2026-11-13; `experiments/configs/NB-092.md` |
| 4j | NB-096 (averaging probability 0.8): worse overall, p stays 0.5. Recipe-level tuning exhausted; a different approach is next (to be planned) | 2026-11-13; `experiments/configs/NB-092.md` |
| 4k | HO-001 held-out-image audit (`scripts/lg_heldout.py`, no training) | completed 2026-11-13: since NB-079 nothing improves retrieval of held-out images; lr 3e-4 ties, repetition averaging slightly worse; decisions move to `test_held_4rep`; base recipe returns to NB-079; `docs/37` |
| 4l | NB-097 finer time bins (pool2 2, from random weights, vs NB-084); HO-002 held-out score along NB-079's epochs; D2 raw-EEG ridge reference; then NB-098 to NB-100 | NB-097 completed 2026-11-13: rejected (selected vs NB-084 on `test_held_4rep`: Top-100 −2 [−108, +92], invNR −0.0083 [−0.0135, −0.0026]); NB-098 dropped; HO-002 completed 2026-11-14: no early peak (epochs 10–30 about −100 Top-100 vs the average, 60 and 90 tie), schedule stays; D2 completed 2026-11-14: ridge at the no-EEG floor (held-out invNR 0.588 vs constant 0.578, NB-084 0.732), network adds a lot; held-out test images sit near the mean target, weight invNR over Top-100; NB-100 (dropout 0.5) completed 2026-11-14: rejected (invNR −0.0035 [−0.0054, −0.0016]); rules and commands in `experiments/configs/NB-097.md` |
| 4m | NB-101: THINGS-EEG1 + Gifford pretraining (NB-101P), then the NB-079 recipe; judged on held-out invNR vs the NB-079 average | completed 2026-11-16: rejected (HO-101 invNR −0.0031 [−0.0055, −0.0005], Top-100 −47); only 3,480 new images; record in `experiments/configs/NB-101.md` |
| 4n | ENS-002: per-window prediction ensembles (E2, E3, E11, fixed in advance) judged on held-out images vs the NB-079 average | completed 2026-11-16: no clear (E11 invNR +0.0033 [+0.0013, +0.0055], Top-5 35 vs 37); record in `experiments/configs/ENS-002.md` |
| 4o | Nov 17–19 screens judged on held-out invNR, including T200 (the 200 held-out test images only): NB-102 EEGConformer, NB-103 self-distillation, NB-104 dropout 0, BN-001 test-time batchnorm, NB-105–108 wider EEGNet (F1 128/256, with Gifford pretraining), NB-109 regression aux, NB-110 extra seeds, NB-111 concept-blended targets, PP-001/002 post-processing, ENS-003/006 ensembles | completed 2026-11-19: all rejected or no gain; seed noise is about ±0.002 invNR; E11 (11-model per-window ensemble, `results/ENS-002/E11`) is best on full and T200; per-experiment records in `experiments/configs/` |
| 4p | Upload E11 | uploaded by the user 2026-11-19: sealed Top-5 subject-agg 0.000618 (1.35× NB-083); one upload slot left, only for something beating E11 on T200 by > 0.002 |
| 4q | Literature pass: NB-112 blurred targets, NB-113 shallow-layer aux head, NB-114 cross-participant (SCORE-style) batches; then PR-001 learned prior on E11 and ENS-008 E11 + EEGConformer | completed 2026-11-21: NB-112 T200 −0.0022, NB-113 −0.0004, NB-114 −0.046 (rejected); PR-001 kept the identity (no change); ENS-008 +0.0003 (no gain). E11 stays |
| 4r | Final day (Fable pass 6): NB-115 stim_test-trained members (V gate on T100b, then F34/35/36 into E11) and ENS-009 E11b/E22 peer ensembles as fallback; one chain `scripts/final_day_chain.ps1` | prepared 2026-11-21, not run; deadline 23:59 UTC; rules, commands and upload order in `experiments/configs/NB-115.md` |
| 4s | Final-day chain and last sealed upload | completed 2026-11-21: gate PASS, F34/35/36 trained; E11 + F3 uploaded, sealed 0.000603 vs E11 0.000618 (tie). Track closed; counted score E11 0.000618; summary `docs/38-track1-final-summary.md` |
| 5 | a new ATCNet recipe | only revisit with a materially different, predeclared architecture hypothesis; NB-036/037's explicit recipe is rejected at 5.50% Top-5 |
| 6 | ensemble of retained models | only if component models make different errors and combined inference stays within the one-A100, 80-minute contest limit |

For every comparison, preserve the baseline dataset, split, seed list, and
metric. Otherwise it is not an interpretable comparison.

## Low-RAM iteration protocol

The local machine cannot safely use NeuralBench's cluster-oriented worker
configuration. Test ideas quickly without letting a faster but weaker proxy
choose a submission candidate.

1. **Smoke test:** use the official in-process debug profile (two epochs, five
   batches) to catch configuration, data-shape, GPU and packaging failures.
2. **Single-seed screen:** use seed 33, the cached Xu2025Alljoined split,
   `num_workers=0`, batch 64, and the same one-window-hour epoch cap. Run the
   full validation set only every 2--3 epochs; do not use test metrics to select
   a configuration. This is for rejecting weak ideas cheaply, not promotion.
3. **Confirmation:** for a screen that improves the validation proxy, repeat
   the same candidate with full validation every epoch and the original batch
   size before comparing test metrics. Then replicate on seeds 34 and 35 before
   promoting a modeling change.

NB-008 passed its predeclared high-exposure gate (epoch-5 validation rank
0.512418 versus the 0.508775 threshold). NB-009 completed the seed-33,
40-epoch, ten-window-hours-per-epoch confirmation with zero workers and full
validation every epoch. It selected epoch 37 and reported 0.1097500
subject-aggregated Top-5 after 22,520 updates. Both NB-009 and NB-006 use the
same 200-image test gallery: the `_size=250` suffix denotes a requested cap,
which falls back to the available 200 labels. This is a valid one-seed exposure
comparison; repeat before promotion.

NB-010's frozen-REVE readiness smoke test completed successfully. NB-011 then
narrowly passed its separate frozen-REVE validation gate, but the matched
NB-012 confirmation reached 4.50% Top-5 versus NB-009 EEGNet's 10.975% on the
same 200-image gallery. NB-013 then replicated the high-exposure EEGNet result
at 10.40% on seed 34. Reject this frozen-probe REVE setting. Before using a
third seed, NB-014 asks one cheap, validation-only question: can NB-013's
selected weights benefit from a fresh five-epoch low-learning-rate phase? It
rejected that recipe: validation rose only `0.0005659`, below the predeclared
`0.001` margin. NB-015 then completed the seed-35 replication at 13.1500%
Top-5, yielding a three-seed high-exposure mean of 11.5083%. Freeze this recipe
as the comparison baseline. NB-016 completed its validation-only selective
REVE fine-tuning gate at validation rank 0.5146240, below its predeclared
0.5160809 threshold. Reject and park REVE rather than tuning it further on the
shared public split. NB-017 now establishes the stricter EEGNet transfer
baseline: 16 train, two validation, and two test participants with three
disjoint image galleries. It validates every epoch and disables its test phase.

## Submission discipline

- Never upload the synthetic debug ZIP.
- Never use the sealed evaluation split or infer its gallery.
- Retain the exact checkpoint, configuration, and Git commit used for every
  uploaded model.
- Record every external public dataset and an approximate compute estimate.
- Use warm-up submissions to test integration, not to run random searches.

The final ranking uses sealed submissions. Keep a reproducible package ready
before the sealed phase, because that phase permits only one submission per
participant per day.
