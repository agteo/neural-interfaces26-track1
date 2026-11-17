# Submission artifacts

Use this directory to make competition-ready submission packages easy to find.

- Put a submission package here only after it has passed its documented replay or contract check.
- Keep each package's source experiment artifact and checksum recorded in `experiments/configs/` and `experiments/ledger.csv`.
- Do not move historical packages from `results/NB-XXX/` without also updating every recorded artifact reference.

## Packages

| ZIP | SHA-256 | Contents | Status |
|---|---|---|---|
| `NB-078-seed34-chnames.zip` | `ba95ba785cedd1e64500e9b3b38a00a5cb52de251d088cad23bcbfe1a0113c5f` | NB-078 weights + training `ch_names`; wrapper permutes platform channels by name | uploaded 2026-11-08: sealed Top-5 subject-agg 0.00032 (Top-1 0.000071) |
| `NB-083-seed34-wide-final.zip` | `5d85afc568c59ff4eb50e6bd0889915b6ba5aa77846ae8dfeb8dd4f7b7f49401` | NB-083 wide EEGNet, 90 epochs, 17 training participants + `ch_names` + `model_kwargs` | uploaded 2026-11-09: sealed Top-5 subject-agg **0.000457** (Top-1 0.000106), rank 63rd; best sealed score so far (dev 72 hits) |
| `NB-082-seed34-wide.zip` | `4805a09de0f7bbb106f09173b3af389b51a3972c4fb3a5a213edba3a5eaeec4b` | NB-082 wide EEGNet (F1 32, D 4, F2 128; 90 epochs; 16 participants) + `ch_names` + `model_kwargs` | replay passed 2026-11-08; ready to upload (expected about 0.0006) |
| `NB-085-seed34-gifford-avg30-89.zip` | `05000aa70219157182c53ff8ff8ea9168c28e09235d6144552a6e78d1ad57355` | NB-085 (17 participants, NB-079P Gifford-pretrained) uniform weight average of epochs 30-89 (`averaged-epochs-30-89.ckpt`, `88e5abef…3fa6`) + `ch_names` + `model_kwargs` | replay passed 2026-11-17; ready to upload; declare Gifford2022Large / THINGS-EEG2 as pretraining data |
| `E11-ensemble-11xEEGNet.zip` | `cbc08a01dc49dd5efd1e038dce4f3ff79f99d1a9b21d5825b2c43ee7f9fdc465` | ENS-002 E11: 11 cell-5 wide EEGNets (NB-079/084/087/092/093/094/095/096/097/100/101; epoch 30-89 averages, NB-084 selected), each output divided by its mean window norm, then averaged (`submission_eegnet_ensemble.py`); 69 MB | replay passed 2026-11-17; matches independently loaded members exactly; held-out invNR +0.0033 [+0.0013, +0.0055] vs NB-079 avg; declare Gifford2022Large / THINGS-EEG2 and THINGS-EEG1 (NB-101 member) as pretraining data |
| `MeanEmbedding-floor.zip` | `836fa6ec2f18cd784bf459a4cf6f4b8f1812eb292e33a3daf6ef35732c63d5f6` | organizer constant solver + mean public-image DINOv2 target | loads and predicts; ready to upload (chance-floor measurement) |

Available but not built: `NB-085-seed34-gifford-final.zip` (LG-085 85 hits; passes its upload rule; held while the recipe is improved; commands in `experiments/configs/NB-085.md`). It must declare Gifford2022Large / THINGS-EEG2 as public pretraining data.

The package directories beside each ZIP hold `provenance.json`. ZIP files
and `weights.*` are git-ignored; rebuild with `scripts/package_sealed_submission.py`.
