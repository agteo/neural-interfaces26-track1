# 38 — Track 1 final summary (EEG-to-image retrieval)

Written 2026-11-22, after the sealed phase closed (2026-11-21 23:59 UTC).
This is the end-of-track record. Per-run details are in
`experiments/ledger.csv` (164 rows) and `experiments/configs/`.

## Outcome

- **Counted sealed score: 0.000618** Top-5 subject-aggregated (Top-1
  0.000141), from E11, an 11-model EEGNet per-window ensemble.
- Ranking is best of the last five sealed uploads; all five slots were used.
- **Leader: about 0.001123** (about 1.8× ours). The user reported our rank as
  outside the top 100.

| Upload | Date | What | Sealed Top-5 (subject-agg) |
|---|---|---|---|
| 1 | 2026-11-06 | NB-078 EEGNet, native channel order | 0.000112 (chance: channel-order mismatch) |
| 2 | 2026-11-08 | NB-078 + channel-name permutation | 0.00032 |
| 3 | 2026-11-09 | NB-083 wide EEGNet final model | 0.000457 |
| 4 | 2026-11-19 | **E11** 11-model ensemble | **0.000618** |
| 5 | 2026-11-21 | E11 + NB-115F34/35/36 (trained also on `stim_test`) | 0.000603 |

The last upload was a tie with E11: −2.4%, well inside the roughly ±11%
sealed noise. Adding the 200 `stim_test` concepts neither helped nor hurt
measurably.

## What worked (in order of effect)

1. **Channel order by name** (upload 1 → 2, about 3×). The sealed platform
   delivers channels in a different order. The wrapper permutes them by name
   into the training order. This was the single largest gain, and it was a bug
   fix.
2. **Per-window channel normalization + 24/120 pre-stimulus mask**
   (NB-038/039 onward): +1.25 points Top-5 on the strict split. Promoted
   after three paired positives.
3. **Wider EEGNet, longer schedule** (NB-082/084: F1=32→64, D=4, F2=256):
   doubled large-gallery Top-5. Width saturates at F1=64–128
   (NB-105/106/107).
4. **Gifford2022Large (THINGS-EEG2) pretraining, then Xu2025 fine-tuning**
   (NB-079P → NB-079). This is the base recipe. Gifford helps as
   pretraining, but hurts as co-training (NB-087).
5. **Epoch 30–89 weight averaging** (NB-086). It removes the epoch-selection
   lottery and gives the same mean.
6. **Per-window ensemble of 11 models** (E11, ENS-002). Held-out invNR
   +0.0033 full and +0.0055 T200 vs the NB-079 average, and 1.35× NB-083
   sealed.

## What did not work (all judged on held-out images)

- **Architectures:** REVE frozen/selective fine-tuning (NB-010–016), BENDR
  LoRA, ATCNet (NB-036/037), EEGConformer (NB-102), finer time bins (NB-097).
- **Training tweaks:** lr 3e-4/6e-4, batch 256, repetition averaging
  (NB-092–096; these gained on training images only), dropout 0 and dropout
  0.5 (NB-104, NB-100), self-distillation (NB-103), teacher–student
  distillation.
- **Loss and target changes:**
  - gallery InfoNCE (NB-080);
  - centered-cosine regression aux (NB-109);
  - concept-blended targets (NB-111);
  - blurred targets (NB-112);
  - shallow-layer aux head (NB-113);
  - cross-participant SCORE-style batches (NB-114, −0.046 T200, the worst
    result);
  - learned prior on E11 outputs (PR-001; kept the identity).
- **More data:** THINGS-EEG1 pretraining (NB-101, different paradigm, only
  +21% images); `stim_test` training (NB-115: no harm on held-out halves, tie
  sealed).
- **Inference-time:** prediction-time shift averaging (LG-091A),
  test-time batchnorm (BN-001), centering, constant shift / norm reweighting
  (PP-001/002).
- **Bigger ensembles:** E11 + wide nets, E11 + EEGConformer, peer ensembles
  E11b/E22 (ENS-003/005/006/008/009). Ensembling saturated at E11.

## Lessons on evaluation

- **Measure on images the model never trained on.**
  - The 16,740-image large gallery (`docs/36`) is 98% training images. It
    rewarded memorization: three "wins" (lr, repetition averaging, batch 256)
    were training-image gains only (`docs/37`).
  - `scripts/lg_heldout.py` `test_held_4rep` fixed this. Its T200 set (200
    held-out test images only) was the closest analogue to the sealed
    gallery.
  - The full gallery and T200 can move in opposite directions (PP-001).
- **Seed noise is about ±0.002 held-out invNR** (NB-110). Single-run
  differences below that are ties.
- **Sealed noise is about ±11% at about 80 hits.** The dev-to-sealed ratio
  was consistent: E11's 1.35× over NB-083 matched the pre-upload estimate.
  Small dev gains (< +0.005 invNR) are not visible in the sealed score.
- **The gap to the leader is roughly 2×.** Nothing tried within the
  EEGNet/ClipLoss family moved held-out retrieval by more than a few
  thousandths after NB-079. The remaining gap likely needs a different idea
  (for example a much stronger pretrained EEG encoder or a different target
  space), not tuning.

## Operational notes

- **Shared 16 GB laptop with track2/track3.** Training uses about 6–8 GB RAM;
  large-gallery evaluation peaks at about 8.7 GB.
  - Runs were gated on a free machine (`scripts/gate_then_chain.ps1`) and
    paused on low RAM (`scripts/ram_guard.ps1`).
  - Chains use `Start-Process -Wait`, because of the PowerShell 5.1
    stderr/quoting issues.
- **Deadline:** the sealed phase ended at 23:59 **UTC** (the YAML), not AoE
  as the timeline page said.
- **Runtime:** the limit is 60 minutes. E11 ran in 932 s; 14 members fitted
  comfortably.

## Where things are

- **Packages:**
  - `submission/E11-ensemble-11xEEGNet.zip` (counted);
  - `submission/E11-plus-NB115F3.zip`;
  - `submission/ENS-009-E22.zip`;
  - `submission/NB-085-seed34-gifford-avg30-89.zip`.
- **Records:** `experiments/ledger.csv`, `experiments/configs/*.md`,
  `experiments/direction.md`, `experiments/plan.md`.
- **Docs:** `docs/36` (large-gallery metric), `docs/37` (held-out audit) and
  this file.
