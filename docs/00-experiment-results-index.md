# Experiment results index

> **Track closed (2026-11-22):** [38 — Track 1 final summary](38-track1-final-summary.md)
> gives the counted sealed score (E11, 0.000618), all five uploads, what worked and what
> did not, and lessons on evaluation.

> **Start here (2026-11-13):** [37 — Held-out-image audit and next directions](37-held-out-image-audit-and-next-directions.md)
> explains why large-gallery scores from NB-092 to NB-096 overstate progress, which metric to use now
> (`scripts/lg_heldout.py`), and the ordered list of next experiments. Runs and commands:
> `experiments/configs/NB-097.md`.
> Latest (2026-11-16): NB-101, THINGS-EEG1 pretraining, rejected —
> `experiments/configs/NB-101.md`; ENS-002, ensembles on held-out images, no
> clear — `experiments/configs/ENS-002.md`.

This page is the portable entry point for experiment status and findings. It
is intended for machines that have the Git repository but not the external
datasets, NeuralBench caches, checkpoints, or raw job files.

## Current experiment table

| Experiment | Dataset | Seed | Status | Subject-aggregated Top-5 | Decision | Detailed report |
|---|---|---:|---|---:|---|---|
| HIST-001 | Xu2024Alljoined | 33 | completed | 2.7995% | historical reference | This page |
| HIST-002 | Xu2024Alljoined | 34 | completed | 3.7760% | historical reference | This page |
| HIST-003 | Xu2024Alljoined | 35 | completed | 4.2969% | historical reference | This page |
| NB-001 | Xu2024Alljoined | 33 | completed | 3.4505% | investigate | [Understanding NB-001](08-understanding-nb001-results.md) |
| NB-002 | Xu2025Alljoined | 33 | completed | 2.7000% | investigate | [Understanding NB-002](07-understanding-nb002-results.md) |
| NB-003 | Xu2025Alljoined | 34 | completed | 2.6500% | investigate | [Understanding NB-003](09-understanding-nb003-results.md) |
| NB-004 | Gifford2022Large | 33 | completed | 3.5000% | investigate | [Understanding NB-004](05-understanding-nb004-results.md) |
| NB-005 | Xu2025Alljoined | 35 | completed | 3.0250% | promote as comparison baseline | [Understanding NB-005](11-understanding-nb005-results.md) |
| NB-006 | Xu2025Alljoined | 33 | completed | 3.1250% | investigate | [Post-NB-005 findings](12-post-nb005-findings-and-next-steps.md) |
| NB-007 | Xu2025Alljoined | 33 | completed | not a score run | reject worker profile | [Post-NB-005 findings](12-post-nb005-findings-and-next-steps.md) |
| NB-008 | Xu2025Alljoined | 33 | completed | validation-only gate | investigate (passed) | [Post-NB-005 findings](12-post-nb005-findings-and-next-steps.md) |
| NB-009 | Xu2025Alljoined | 33 | completed | 10.9750% (200-image gallery) | investigate; one seed | [Understanding NB-009](13-understanding-nb009-results.md) |
| NB-010 | Xu2025Alljoined debug | 33 | completed | readiness only | investigate | [Post-NB-005 findings](12-post-nb005-findings-and-next-steps.md) |
| NB-011 | Xu2025Alljoined | 33 | completed | validation rank 0.513081; test skipped | investigate (narrow gate pass) | [Understanding NB-011](17-understanding-nb011-results.md) |
| NB-012 | Xu2025Alljoined | 33 | completed | 4.5000% (200-image gallery) | reject frozen probe | [Understanding NB-012](18-understanding-nb012-results.md) |
| NB-013 | Xu2025Alljoined | 34 | completed | 10.4000% (200-image gallery) | investigate; strong replication | [Understanding NB-013](20-understanding-nb013-results.md) |
| NB-014 | Xu2025Alljoined | 34 | completed | validation rank 0.581472; test skipped | reject low-LR continuation gate | [NB-014 record](../experiments/configs/NB-014.md) |
| NB-015 | Xu2025Alljoined | 35 | completed | 13.1500% (200-image gallery) | promote high-exposure comparison baseline | [Understanding NB-015](21-understanding-nb015-results.md) |
| NB-016 | Xu2025Alljoined | 33 | completed | validation rank 0.514624; test skipped | reject selective fine-tuning | [Understanding NB-016](22-understanding-nb016-results.md) |
| NB-017 | Xu2025Alljoined | 33 | completed | validation rank 0.506315; test skipped | investigate; five epochs underpowered | [NB-017 record](../experiments/configs/NB-017.md) |
| NB-018 | Xu2025Alljoined | 33 | completed | validation rank 0.562166; test skipped | investigate; full-gallery validation next | [Understanding NB-018](23-understanding-nb018-results.md) |
| NB-019 | Xu2025Alljoined | 33 | completed | 5.7500% (200-image validation gallery) | investigate; replicate seed on identical manifest | [Understanding NB-019](24-understanding-nb019-results.md) |
| NB-020 | Xu2025Alljoined | 34 | completed | validation rank 0.552763; test skipped | investigate; full-gallery validation completed in NB-021 | [NB-020 record](../experiments/configs/NB-020.md) |
| NB-021 | Xu2025Alljoined | 34 | completed | 5.5000% (200-image validation gallery) | investigate; seed-35 replication next | [Understanding NB-020/NB-021](25-understanding-nb020-nb021-results.md) |
| NB-022 | Xu2025Alljoined | 35 | completed | validation rank 0.575938; test skipped | investigate; full-gallery validation completed in NB-023 | [NB-022 record](../experiments/configs/NB-022.md) |
| NB-023 | Xu2025Alljoined | 35 | completed | 6.2500% (200-image validation gallery) | investigate; three-seed strict baseline frozen | [Understanding strict baseline and channel dropout](26-strict-baseline-and-channel-dropout.md) |
| NB-024 | Xu2025Alljoined | 33 | completed | validation rank 0.554628; test skipped | reject after NB-025 retrieval | [NB-024 record](../experiments/configs/NB-024.md) |
| NB-025 | Xu2025Alljoined | 33 | completed | 5.5000% (200-image validation gallery) | reject 5% zero-mask channel-dropout recipe | [NB-025 record](../experiments/configs/NB-025.md) |
| NB-026 | Xu2025Alljoined | 33 | completed | validation rank 0.562331; test skipped | investigate; full-gallery validation completed in NB-027 | [NB-026 record](../experiments/configs/NB-026.md) |
| NB-027 | Xu2025Alljoined | 33 | completed | 4.7500% (second 200-image validation gallery) | investigate; replicate model seed on second split | [NB-027 record](../experiments/configs/NB-027.md) |
| NB-028 | Xu2025Alljoined | 34 | completed | validation rank 0.565153; test skipped | investigate; full-gallery validation completed in NB-029 | [NB-028 record](../experiments/configs/NB-028.md) |
| NB-029 | Xu2025Alljoined | 34 | completed | 5.7500% (second 200-image validation gallery) | investigate; second baseline seed series complete | [NB-029 record](../experiments/configs/NB-029.md) |
| NB-030 | Xu2025Alljoined | 33 | completed | validation rank 0.568142; test skipped | investigate; full-gallery validation completed in NB-031 | [NB-030 record](../experiments/configs/NB-030.md) |
| NB-031 | Xu2025Alljoined | 33 | completed | 6.2500% (first strict validation gallery) | investigate; replicate on second split | [NB-031 record](../experiments/configs/NB-031.md) |
| NB-032 | Xu2025Alljoined | 33 | completed | validation rank 0.562752; test skipped | investigated by NB-033 full-gallery validation | [NB-032 record](../experiments/configs/NB-032.md) |
| NB-033 | Xu2025Alljoined | 33 | completed | 7.0000% (second 200-image validation gallery) | paired evidence later promotes fixed 24/120 mask; no mask-only tuning | [NB-033 record](../experiments/configs/NB-033.md) |
| NB-034 | Xu2025Alljoined | 33 | completed | validation rank 0.501252; no retrieval | default ATCNet auto-scaled; not a valid 30-epoch comparison | [ATCNet short-window configuration](29-atcnet-short-window-configuration.md) |
| NB-035 | Xu2025Alljoined | 33 | completed | validation rank 0.505868; no retrieval | explicit short-window ATCNet passed technical viability; full 30-epoch comparison is eligible | [ATCNet short-window configuration](29-atcnet-short-window-configuration.md) |
| NB-036 | Xu2025Alljoined | 33 | completed | validation rank 0.584116; NB-037 retrieval 5.5000% | reject this explicit recipe after full-gallery evaluation | [Why the ATCNet recipe is parked](30-atcnet-30-epoch-confirmation.md) |
| NB-037 | Xu2025Alljoined | 33 | completed | 5.5000% (strict 200-image validation gallery) | reject this ATCNet recipe; return to NB-033 model-seed-34 mask replication | [ATCNet 30-epoch confirmation](30-atcnet-30-epoch-confirmation.md) |
| NB-038 | Xu2025Alljoined | 34 | completed | validation rank 0.570575; NB-039 retrieval 7.0000% | promote fixed 24/120 mask as comparison component | [Strict mask evidence](28-strict-transfer-baselines-and-timing-mask.md) |
| NB-039 | Xu2025Alljoined | 34 | completed | 7.0000% (strict 200-image validation gallery) | promote fixed 24/120 mask; no mask-variant tuning | [Strict mask evidence](28-strict-transfer-baselines-and-timing-mask.md) |
| NB-040 | Xu2025Alljoined | 34 | completed | technical smoke: adversary active; best rank 0.515403; no retrieval | mechanics pass; 30-epoch paired comparison is eligible | [Source-side participant invariance](31-source-side-participant-invariance.md) |
| NB-041 | Xu2025Alljoined | 34 | planned | pending | paired 30-epoch source-transfer comparison | [NB-041 record](../experiments/configs/NB-041.md) |
| NB-042 to NB-079 | see `experiments/ledger.csv` | — | completed | see ledger | see `experiments/direction.md` | per-experiment records in `experiments/configs/` |
| LG-076 / LG-078 / LG-080 | Xu2025Alljoined, 16,740-image gallery | 34 | completed | 0.1254% / 0.1045% / 0.1135% | large-gallery metric adopted | [Large-gallery evaluation](36-large-gallery-evaluation.md) |
| NB-080 | Xu2025Alljoined | 34 | completed | 0.1135% (large gallery) | reject gallery-negative InfoNCE | [NB-080 record](../experiments/configs/NB-080.md) |
| RV-001 | Xu2025Alljoined | — | completed | 0.036% (large gallery, chance 0.030%) | reject frozen REVE ridge | [RV-001 record](../experiments/configs/RV-001.md) |
| NB-081 | Xu2025Alljoined | 34 | completed | 0.125% (large gallery); invNR 0.673 | promote three-pass budget | [NB-081 record](../experiments/configs/NB-081.md) |
| NB-082 | Xu2025Alljoined | 34 | completed | 0.245% (large gallery); invNR 0.704 | promote wide EEGNet; sealed package built | [NB-082 record](../experiments/configs/NB-082.md) |
| NB-083 | Xu2025Alljoined | 34 | completed | 0.215% (large gallery); invNR 0.704 | final-model upload candidate | [NB-083 record](../experiments/configs/NB-083.md) |
| NB-084 | Xu2025Alljoined | 34 | completed | 0.278% (large gallery, 93 hits); invNR 0.710 | width saturated: small consistent gain below promotion bar; not packaged | [NB-084 record](../experiments/configs/NB-084.md) |
| NB-079 | Gifford2022Large then Xu2025Alljoined | 34 | completed | 0.293% (large gallery, 98 hits); invNR 0.717 | no gain under the predeclared rule (vs NB-084 93 hits, 0.710); not packaged | [NB-079 record](../experiments/configs/NB-079.md) |
| NB-085 | Gifford2022Large then Xu2025Alljoined | 34 | completed | 0.254% (large gallery, 85 hits); invNR 0.713 | final model of the NB-079 recipe; passes the upload rule, held unpackaged while the recipe is improved | [NB-085 record](../experiments/configs/NB-085.md) |
| NB-086 | Gifford2022Large then Xu2025Alljoined | 34 | completed | NB-079 avg 0.296% (99 hits), invNR 0.718; NB-085 avg 0.293% (98 hits), invNR 0.718 | weight averaging: no gain over NB-079, but recovers NB-085's unlucky selection; NB-085 average is the recommended upload form | [NB-086 record](../experiments/configs/NB-086.md) |
| NB-087 | Xu2025Alljoined + Gifford2022Large mixed, from NB-079P | 34 | completed | average 0.218% (large gallery, 73 hits); invNR 0.696 | joint fine-tuning rejected (below both reject thresholds vs NB-079 average 99 hits, 0.718) | [NB-087 record](../experiments/configs/NB-087.md) |
| NB-088 | Xu2025Alljoined, from NB-079P | 34 | completed | average Top-5 191 / Top-100 2744 hits (four participants); invNR 0.715 | augmentation + DINOv2 soft targets rejected (Top-100 −132 vs NB-079 average) | [NB-088 record](../experiments/configs/NB-088.md) |
| NB-090 | Xu2025Alljoined, validation participants also on half the images | 34 | completed | Top-100 ×1.07 on held-out images | ceiling diagnostic: signal-limited | [NB-088 record](../experiments/configs/NB-088.md) |
| NB-093 | Xu2025Alljoined, from NB-079P | 34 | completed | average Top-5 233 / Top-100 2969 hits (four participants); invNR 0.7206 | max lr 3e-4 clears the bar (Top-100 +93 [+27, +158]); new baseline recipe | [NB-092 record](../experiments/configs/NB-092.md) |
| NB-092 | Xu2025Alljoined, from NB-079P | 34 | completed | average Top-5 247 / Top-100 3059 hits (four participants); invNR 0.7212 | repetition averaging on NB-093: Top-100 +90 [+11, +169], invNR +0.0006 [−0.0001, +0.0012]; provisional gain, NB-095 stacked on it | [NB-092 record](../experiments/configs/NB-092.md) |
| NB-095 | Xu2025Alljoined, from NB-079P | 34 | completed | average Top-5 253 / Top-100 3036 hits (four participants); invNR 0.7208 | max lr 6e-4 on NB-092: no gain vs NB-093, tie with NB-092 (invNR −0.0004); rate settles at 3e-4, NB-092 is the best recipe | [NB-092 record](../experiments/configs/NB-092.md) |
| NB-094 | Xu2025Alljoined, from NB-079P | 34 | completed | average Top-5 257 / Top-100 3113 hits (four participants); invNR 0.7211 | batch 256 + lr 6e-4 on NB-092: tie (Top-100 +54 [−13, +121], invNR −0.0000); about 20% faster | [NB-092 record](../experiments/configs/NB-092.md) |
| ENS-001 | saved evaluations of NB-092 to NB-095 | — | completed | best invNR 0.7234 (four-model ensemble); Top-100 no higher than NB-094 | prediction ensembles raise overall rank, not Top-k; not adopted | [NB-092 record](../experiments/configs/NB-092.md) |
| NB-096 | Xu2025Alljoined, from NB-079P | 34 | completed | average Top-5 245 / Top-100 3088 hits (four participants); invNR 0.7190 | averaging probability 0.8 on NB-094: worse overall (invNR −0.0021 [−0.0025, −0.0017]); p stays 0.5 | [NB-092 record](../experiments/configs/NB-092.md) |
| HO-001 | twelve saved large-gallery evaluations, held-out images only | — | completed | held-out 4-repeat Top-100: NB-084 476, NB-079 average 561, NB-094 574 (chance 96); invNR 0.7320 / 0.7433 / 0.7385 | since NB-079 no change helps on images the model never saw; lr 3e-4 ties, repetition averaging slightly worse; base recipe returns to NB-079; held-out metric replaces the pooled one | [Held-out-image audit](37-held-out-image-audit-and-next-directions.md) |
| NB-097 | Xu2025Alljoined, random initialization | 34 | completed | held-out 4-repeat Top-100: selected 474, average 488 (NB-084 476); invNR 0.7237 / 0.7285 (NB-084 0.7320) | 15 time bins instead of 3 at the final layer: rejected (selected invNR −0.0083 [−0.0135, −0.0026]); NB-098 dropped | [NB-097 record](../experiments/configs/NB-097.md) |
| HO-002 | NB-079 candidates at epochs 10–90, held-out images only | — | completed | held-out 4-repeat Top-100: 460 / 447 / 448 / 544 / 540 / 570 at epochs 10 / 20 / 30 / 45 / 60 / 90 (average 561) | no early peak; held-out rises with training; schedule and 30–89 average stay | [NB-097 record](../experiments/configs/NB-097.md) |
| D2 | raw-EEG ridge, no network, held-out images | — | completed | held-out 4-repeat Top-5 0 / Top-100 272, invNR 0.588; constant predictor with no EEG 0.578 (NB-084 0.732) | linear read-out at the no-EEG floor, network adds a lot; held-out test images sit near the mean target, so prefer invNR over Top-100 | [NB-097 record](../experiments/configs/NB-097.md) |
| NB-100 | Xu2025Alljoined, from NB-079P | 34 | completed | held-out 4-repeat Top-5 37 / Top-100 543, invNR 0.7399 (NB-079 average 37 / 561 / 0.7433) | dropout 0.5: rejected (invNR −0.0035 [−0.0054, −0.0016]); seen Top-100 −118, so less memorization without a held-out gain | [NB-097 record](../experiments/configs/NB-097.md) |
| NB-101 | Xu2025Alljoined, from NB-101P (Gifford + THINGS-EEG1, 48 participants) | 34 | completed | held-out 4-repeat Top-5 42 / Top-100 514, invNR 0.7402 (NB-079 average 37 / 561 / 0.7433) | THINGS-EEG1 pretraining: rejected (invNR −0.0031 [−0.0055, −0.0005]); only 3,480 new images | [NB-101 record](../experiments/configs/NB-101.md) |
| ENS-002 | per-window prediction ensembles, held-out images | — | completed | held-out 4-repeat Top-5 / Top-100 / invNR: E2 (079+101) 42 / 542 / 0.7432; E3 (+084) 40 / 529 / 0.7406; E11 (all 11) 35 / 569 / 0.7466 (NB-079 average 37 / 561 / 0.7433) | no clear: E11 invNR +0.0033 [+0.0013, +0.0055] but Top-5 −2; not pursued (would need 11 retrained members) | [ENS-002 record](../experiments/configs/ENS-002.md) |
| Sealed | hidden 2026 Alljoined cohort | — | — | NB-078 native order 0.000112; with channel names 0.00032; leader 0.001123 | electrode order explained the first score | [Large-gallery evaluation](36-large-gallery-evaluation.md) |

Current state (2026-11-10): the best sealed score is NB-083 at 0.000457 (Top-5 subject-aggregated, rank 63rd at upload). The best large-gallery development result is NB-079 at 98 hits, inverse normalized rank 0.717. NB-085, its 17-participant final model, reached 85 hits (within noise) and passes the upload rule; its epoch 30-89 weight average (NB-086) reaches 98 hits and is the recommended upload form, held while the recipe is improved. NB-087, keeping Gifford in the mix during fine-tuning, fell to 73 hits and was rejected. Sealed uploads are listed in `experiments/ledger.csv` (`SEALED-*` rows).

The scores across different datasets are not direct model comparisons. Their
candidate galleries, participants, recording setups, and aggregation behavior
can differ. Use each dataset's controlled seed series for scientific
comparisons.

## Historical Xu2024 runs

HIST-001 through HIST-003 were 40-epoch EEGNet runs with seeds 33, 34, and 35.
Their subject-aggregated Top-5 scores were 2.7995%, 3.7760%, and 4.2969%, with a
mean of approximately 3.6241%. These runs established a plausible historical
range but are not reproducible artifacts: their checkpoints were deleted and
their exact code and NeuralBench versions were not recorded.

NB-001 reran seed 33 under documented conditions, retained its checkpoint, and
landed inside that historical range. It is the reproducible mechanics baseline.

## Current interpretation

NB-057 completed the 63-channel submission-branch portability test at 16.15%
public subject-aggregated Top-5, above matched NB-050's 13.60%. It is a
one-seed candidate pending official package replay and a seed-34 replication;
it is not directly comparable with strict Xu2025 validation scores. NB-058 and
NB-059 are the next strict-branch teacher/student training and evaluation pair.

NB-058/NB-059 then completed and rejected the first frozen-teacher KL recipe:
7.50% strict Top-5 versus the matched 8.00% baseline. NB-060 is a read-only
loss-scale calibration before one bounded, seed-34 paired distillation test.

- NB-001 verified reproducible local training and checkpoint retention on
  Xu2024Alljoined.
- NB-004 verified the 63-channel warm-up path, including a complete official
  local package replay on real data.
- NB-002 started the higher-priority 32-channel matched-data baseline series.
  Its 2.7% subject-aggregated Top-5 is only modestly above the 2.5% random
  reference for its 200-image gallery.
- NB-003 closely replicated NB-002 at 2.65% subject-aggregated Top-5.
- NB-005 completed the seed series at 3.025%. Across seeds 33–35, the matched
  EEGNet baseline mean is 2.7917%, with a sample standard deviation of 0.2036
  percentage points. This series is now the promoted comparison baseline for
  controlled changes, not a promoted final model.

NB-009 completed the high-exposure seed-33 confirmation and reported 10.9750%
subject-aggregated Top-5 on the same 200-image gallery as NB-006. The
`_size=250` metric suffix is a requested retrieval cap that falls back to the
200 available labels. Its result is valid evidence that greater exposure helps,
but remains a one-seed `investigate`. See
[Understanding NB-009](13-understanding-nb009-results.md).

NB-010 then verified that the locally cached pretrained REVE base model runs on
this GPU. NB-011 narrowly passed its frozen-probe validation-only gate, but the
matched 40-epoch confirmation NB-012 reached 4.5000% subject-aggregated Top-5
on the same 200-image gallery used by NB-009. It therefore rejects this frozen
REVE probe against the current high-exposure EEGNet setting.

NB-014 reset optimizer, learning-rate schedule, and trainer progress while
starting from NB-013's selected model weights. It made a small validation gain
but missed its predeclared practical margin, so its continuation recipe is
rejected without a test evaluation. NB-015 is now the seed-35 high-exposure
replication that completes the comparable three-seed EEGNet series. NB-015
completed at 13.1500%, producing a high-exposure three-seed mean of 11.5083%.
This recipe is now the frozen comparison baseline. NB-016's selective REVE
fine-tuning gate missed its predeclared margin and is rejected; the active next
step is NB-017's joint participant-and-image-held-out EEGNet baseline.

The post-NB-005 findings and next steps are collected in
[Post-NB-005 findings and next steps](12-post-nb005-findings-and-next-steps.md).

NB-019 and NB-021 provide the first two strict-holdout full-gallery results.
Their subject-aggregated Top-5 scores are 5.7500% (seed 33) and 5.5000%
(seed 34) on the same actual 200-image validation gallery, versus the 2.5%
random reference. Their mean is 5.6250% with a 0.1768 percentage-point sample
SD. This is encouraging two-seed evidence, not a promotion: NB-022 changes
only the model seed to 35 and asserts an exact match to the NB-018 manifest.

NB-023 completed that third seed at 6.2500% Top-5. The strict three-seed
series is now 5.7500%, 5.5000%, and 6.2500% (mean 5.8333%, sample SD 0.3819
percentage points) on the one fixed two-participant validation partition.
NB-024 tests one explicitly limited hypothesis: 5% training-only whole-channel
dropout, with the same manifest and 30-epoch budget. Its selected checkpoint
will be judged by a separate full-gallery validation evaluation, not by batch
rank alone.

NB-025 completed that evaluation: the tested 5% training-only whole-channel
zero-mask recipe reached 5.5000% Top-5, below its paired no-mask seed-33
baseline of 5.7500%. It is rejected without seed replication. NB-027 then
measured the unchanged baseline on the second predeclared participant/image
split at 4.7500% Top-5. That is above chance but below the first split's
three-seed range. NB-028 and NB-029 completed the predeclared seed-34
replication and validation-only retrieval evaluation on that exact manifest at
5.7500% Top-5. The paired second-split mean is therefore 5.2500%. NB-030/031
then tested a controlled pre-stimulus zero mask on the first split and reached
6.2500% Top-5 versus its paired 5.7500% baseline. NB-032 completed the
second-split masked training run, including a safe same-artifact resume, and
NB-033 evaluated its exact recorded checkpoint at 7.0000% Top-5 versus paired
NB-027's 4.7500% (+2.2500 points). NB-038/NB-039 then repeated the exact mask
with model seed 34 and reached 7.0000% versus paired unmasked NB-029's
5.7500% (+1.2500 points). The exact 24/120 post-preprocessing mask is now a
promoted strict EEGNet comparison component: all three controlled comparisons
are positive across two strict splits and two model seeds. Do not spend more
GPU time on mask variations. NB-040 begins the separate source-side
participant-invariance branch. See
[Strict mask evidence](28-strict-transfer-baselines-and-timing-mask.md).
The next branch and its training-only inference guard are explained in
[Source-side participant invariance](31-source-side-participant-invariance.md).

## Sources of truth

Use these repository files at different levels of detail:

- `experiments/ledger.csv`: compact machine-readable run ledger;
- `experiments/configs/NB-XXX.md`: authoritative experiment record;
- `docs/*-understanding-nbXXX-results.md`: human-readable interpretation;
- `docs/15-understanding-dataset-exposure.md`: the Xu2025Alljoined trial and
  training-exposure accounting;
- `docs/16-preparing-raw-eeg-data.md`: a safe starting workflow for future
  raw EEG recordings; and
- `docs/19-training-and-learning-rates-primer.md`: a plain-language guide to
  training, checkpoints, learning-rate schedules, and our experiment setup; and
- `docs/27-strict-multisplit-baseline-and-next-steps.md`: strict multi-split
  EEGNet evidence, the NB-032/NB-033 replication decision, and the high-upside
  representation/subject-transfer track; and
- `docs/35-teacher-student-distillation-decision.md`: the agreed post-NB-057
  strict-branch distillation decision and why decoder RL is not the current
  training strategy; and
- `docs/37-held-out-image-audit-and-next-directions.md`: the 2026-11-13
  handover: held-out-image audit, decision metric and next directions; and
- `experiments/direction.md`: current strategy and next experiment; and
- `experiments/plan.md`: ordered execution plan.

Large artifacts deliberately remain outside Git. A pull does not include
datasets, caches, raw logs, resolved configurations saved under the external
results directory, or retained checkpoints. Every completed reproducible run
records its external path and checksum so those artifacts can be transferred
and verified separately when needed.
