# 36 — Large-gallery evaluation and what the sealed score means

## Why the 200-image cells could not see the problem

The sealed phase ranks every (participant, image) query against the whole
hidden gallery. The organizer's published sealed baselines (THINGS-EEG2
trained, scored on the private Alljoined cohort) are 0.000269 (EEGNet) and
0.000328 (EEGITNet) as fractions; our NB-078 scored 0.000112, rank 40 of 41.
The three values are jointly consistent only with about 134,000 queries, so
the hidden gallery holds tens of thousands of images and chance Top-5 is of
the order of 0.0001. Our submission sits at chance; the organizer baselines
are two to three times chance. A 50% Top-5 is not attainable by anyone on
this metric; the attainable goal is several times the organizer baselines.

Our strict development cells rank against 200 images, where a model whose
true image typically lands at the 37th percentile still scores 5 to 8%
Top-5. Against 16,740 images the same model needs the true image in the top
0.03% to score a hit. The 200-image cells therefore cannot rank candidate
models for the sealed regime, and their ±1.5 point noise hides everything.

## The new development metric

`scripts/large_gallery_eval.py` evaluates a retained checkpoint on the two
held-out validation participants of its own split manifest, but on every
image they viewed (16,540 `stim_train` plus 200 `stim_test` images), and
scores with the exact Codabench `objective.py` logic: candidates are the
unique target embeddings, predictions are averaged over repeated presentations
within (participant, image), then L2-normalized and ranked by cosine. It
reports Top-5, Top-1, Top-1%, inverse normalized rank and median rank for
33,480 subject-image queries and 165,940 windows, saves the predictions and
the gallery so post-hoc variants can be scored offline, and takes about eight
minutes on the RTX 4060 Ti. Training participants and the reserved test
participants are never loaded.

## Results so far (cell 5 participants `/13`, `/20`; 16,740 images; chance Top-5 0.0299%)

| Model | Subject-agg Top-5 | Hits / 33,480 | Top-1% | Inverse normalized rank | Median rank |
|---|---:|---:|---:|---:|---:|
| NB-076 ClipLoss, 16 train participants | 0.1254% | 42 | 2.97% | 0.6409 | 5,107 |
| NB-078 ClipLoss, 19 train participants (sealed package) | 0.1045% | 35 | 3.02% | 0.6380 | 5,161 |
| NB-080 gallery-negative InfoNCE | 0.1135% | 38 | 2.79% | 0.6331 | 5,276 |
| RV-001 frozen REVE + ridge (best of 10 variants) | 0.036% | 12 | — | 0.5078 | 8,174 |
| Ensemble NB-076 + NB-080 (normalized mean) | 0.119% | 40 | 3.00% | 0.6449 | 5,013 |
| Ensemble NB-076 + NB-078 + NB-080 | 0.114% | 38 | 3.05% | 0.6447 | 5,004 |
| NB-081 ClipLoss, 90 epochs (3 passes) | 0.125% | 42 | 3.85% | 0.6731 | 4,414 |
| **NB-082 wide EEGNet (617k params), 90 epochs** | **0.245%** | **82** | 5.27% | 0.7041 | 3,730 |
| NB-083 same recipe, 17 training participants | 0.215% | 72 | 5.30% | 0.7042 | 3,730 |
| NB-084 wider EEGNet (1.26M params), 90 epochs | 0.278% | 93 | 5.53% | 0.7099 | 3,619 |
| Ensemble NB-082 + NB-084 (normalized mean) | 0.236% | 79 | 5.21% | 0.7042 | 3,736 |
| LG-079P Gifford-only network, no Xu2025 training | 0.084% | 28 | 2.05% | 0.5633 | 6,892 |
| NB-079 NB-084 fine-tuned from Gifford pretraining | 0.293% | 98 | 6.01% | 0.7170 | 3,477 |

The EEGNet signal is real (about 3.5 to 4 times chance, median rank around
5,100 of 16,740) but far too weak for Top-5 in a large gallery.

## Centering (step 3) is refuted

The hypothesis was that predictions carry a large shared mean component that
makes a few hub images win every query. Measured on NB-078: the mean cosine
between predictions and the mean training-target direction is 0.008, ten
images take only 12% of raw Top-5 slots, and every centering variant
(subtract the mean, subtract half of it, project it out, center both sides)
lowers Top-5 and inverse normalized rank. The submission wrapper gained an
optional `center_vector` path (`scripts/package_sealed_submission.py
--center-vector`), but it must not be used with these models.

## Gallery-negative training (step 2) gives no gain

NB-080 trained with a cross-entropy over all 16,340 training-image targets
and matched NB-076 within counting noise on every large-gallery metric. See
`experiments/configs/NB-080.md`.

## Consequences

- Judge every future candidate on this metric, never on a 200-image cell.
- Promote only differences that exceed counting noise: the SD of the hit
  count at this level is about six hits, so a real improvement needs roughly
  60 or more hits against the 42 of NB-076, or a clear shift in inverse
  normalized rank over two cells.
- Frozen REVE plus ridge (step 4, `scripts/reve_ridge.py`, RV-001) is at
  chance on unseen participants: inverse normalized rank 0.50 for every
  pooling and ridge strength. The pretrained representation does not transfer
  across Alljoined participants under this protocol.
- Seed/recipe ensembles raise inverse normalized rank by about 0.004 and do
  not change Top-5. The EEGNet signal, not its post-processing, is the limit.

## Why the sealed score was at chance: electrode order (measured 2026-11-07)

The development model is about four times chance on a 16,740-image gallery,
yet the sealed score was at chance. Sensitivity tests on NB-076 with the
same participants and gallery:

| Channels presented in | Subject-agg Top-5 | Hits | Top-1% | Inverse normalized rank | Median rank |
|---|---:|---:|---:|---:|---:|
| Native (training) order | 0.125% | 42 | 2.97% | 0.641 | 5,107 |
| Random order (seed 0) | 0.048% | 16 | 1.34% | 0.540 | 7,398 |
| Alphabetical order | 0.021% | 7 | 1.09% | 0.514 | 8,003 |
| Native order + common average reference | 0.075% | 25 | 2.97% | 0.641 | 5,082 |
| Chance | 0.030% | 10 | 1.00% | 0.500 | 8,370 |

A wrong electrode order removes most or all of the signal; alphabetical
order, the most plausible order a platform would use, lands exactly at
chance, which is the sealed outcome. The uploaded wrapper ignored
`meta["ch_names"]`. The reference is not the dominant risk: a common
average reference leaves the rank metrics unchanged.

Consequences: the wrapper now stores the training electrode order and
permutes the platform's channels by canonical name
(`submission/NB-078-seed34-chnames.zip`, same weights as the first upload,
replay passed). The constant `submission/MeanEmbedding-floor.zip` measures
the sealed chance floor (5 / gallery size). Expected sealed score for the
hardened package: about 0.0003 to 0.0004 if order was the problem, about
0.0001 otherwise.

## Sealed confirmation (2026-11-08)

The hardened package scored **0.00032** subject-aggregated Top-5 on the
sealed leaderboard (Top-1 0.000071; unaggregated Top-5 0.000226), 2.9 times
the first upload's 0.000112 with identical weights, inside the predicted
0.0003 to 0.0004 band and level with the organizer's best sealed baseline
(0.000328). The electrode-order diagnosis is confirmed, and the development
metric's ratio to chance (3.5x) transferred to the sealed cohort (about 3x).
From here the leaderboard can only move through genuinely stronger
large-gallery retrieval; every point of inverse normalized rank on the
16,740-image metric is now expected to show up on Codabench.

Leader on 2026-11-08: 0.001123 (about 10x chance, 3.5x ours; Top-1
0.000277; 1,259 s inference versus our 356 s). To match it the development
metric must reach roughly 0.30% subject-aggregated Top-5 (about 100 hits
versus 42) on the 16,740-image gallery.

Revised 2026-11-10 with NB-083's sealed score as a second anchor. Mapping
the leader through the chance floor (0.000112), NB-078 (35 hits, 0.00032)
and NB-083 (72 hits, 0.000457) gives about 130 to 250 hits, most likely
about 190. The 2026-11-08 figure of 100 hits assumed a proportional
relation that NB-083 did not follow (2.1× development gain, 1.43× sealed).
Our best, NB-079 averaged, is 99 hits. Details and assumptions:
`experiments/configs/NB-088.md`.

## Finer metrics and a paired bootstrap (2026-11-10)

`scripts/lg_compare.py` re-scores saved `predictions.npz` files (CPU) with
Top-1/5/20/100 hit counts, per-participant values and a paired bootstrap over
shared queries. On the existing cell-5 evaluations:

- **Relative noise:** Top-5 about 10%, Top-20 about 5%, Top-100 about 2.7%.
- **Paired 95% intervals:** about ±16 hits on a Top-5 difference, ±45 on
  a Top-100 difference and ±0.0008 on an inverse-normalized-rank
  difference.
- **Ranking:** the finer metrics rank models as Top-5 does, and separate
  pairs Top-5 cannot, for example NB-079 average against NB-084:
  Top-100 −134, 95% interval −189 to −79.

Candidates are now judged on the paired Top-100 and inverse-normalized-rank
intervals, with Top-5 required not to fall.

## Training exposure helps the bulk of the ranking (NB-081, 2026-11-07)

Three passes over the training windows instead of one raise inverse
normalized rank from 0.641 to 0.673 and Top-1% from 2.97% to 3.85% with
Top-5 hits unchanged at 42. The proxy flattens after about epoch 60. This is
the new strict baseline budget; see `experiments/configs/NB-081.md`.

## Capacity doubles Top-5 (NB-082, 2026-11-08)

A wider EEGNet (F1=32, D=4, F2=128; 617k parameters) on the three-pass
budget reaches 82 hits versus 42, inverse normalized rank 0.704 and Top-1%
5.27%. This is the first change to clear the promotion bar and is the new
strict baseline and sealed-candidate recipe. Expected sealed score about
0.0006 if the development-to-sealed ratio holds. See
`experiments/configs/NB-082.md`.

## Sealed result of the wide model (2026-11-09)

`NB-083-seed34-wide-final.zip` scored **0.000457** subject-aggregated Top-5
(Top-1 0.000106; unaggregated Top-5 0.000335), rank 63rd, up from 0.00032.
That is 1.43 times the previous upload for a development step of 2.1 times
(35 to 72 hits), so the large-gallery metric predicts the direction of
sealed changes but overstates their size.

## Width and pretraining after NB-082 (2026-11-09)

- Doubling width again (NB-084, 1.26M parameters): 93 hits, inverse
  normalized rank 0.7099. Below the promotion bar, so width is saturating.
- Averaging NB-082 and NB-084: 79 hits, 0.7042. No gain; the two models'
  predictions agree at a mean window cosine of 0.87.
- Gifford2022Large pretraining: the Gifford-only network reaches 28 hits
  and 0.5633 on Xu2025 with no Xu2025 training (about three times chance).
  Fine-tuning NB-084 from it (NB-079) gives 98 hits and 0.7170, below the
  promotion bar.

A final model of the NB-079 recipe (NB-085, 17 participants) reached 85
hits and 0.7126 (within noise of NB-079) and passes its upload rule; it is
held unpackaged while the recipe is improved. Its validation proxy is flat
within ±0.003 from epoch 25, so batch-rank epoch selection picks on noise. See
`experiments/configs/NB-079.md` and `experiments/configs/NB-085.md`.


## Learning rate and the ceiling (2026-11-12)

- **NB-090 ceiling:** adding the evaluated participants' own data on other
  images raises Top-100 by only 7%, so the limit is signal per trial, not
  transfer across people.
- **NB-093:** max learning rate 3e-4, up from 1e-4, is the first change since
  NB-079 to clear the bar. On four participants Top-5 rises from 214 to 233,
  Top-100 from 2876 to 2969 [+27, +158], and invNR from 0.7193 to 0.7206.
- **D1:** averaging repeats at the input is much worse than averaging
  predictions (Top-100 2489 vs 2876).

See `experiments/configs/NB-092.md`.

## Correction: most queries are training images (2026-11-13)

This metric queries unseen participants on every image they viewed, and
16,340 of the 16,740 are images the model trained on through other
participants. The sealed set has new images. Split by image, several gains
recorded above and in `experiments/configs/NB-092.md` exist only on the
training images. Use `scripts/lg_heldout.py` (set `test_held_4rep`) for
decisions; see `docs/37-held-out-image-audit-and-next-directions.md`.
