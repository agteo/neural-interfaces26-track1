# Neural Interfaces 2026 — Track 1

Cross-platform workspace for the EEG-to-image track of the Neural Interfaces
2026 challenge. Development, analysis, and submission packaging happen on the
local computer; NeuralBench cache preparation and model training happen on the
Windows/NVIDIA GPU computer.

For portable run status, metrics, interpretation, and links to each detailed
report, start with [`docs/00-experiment-results-index.md`](docs/00-experiment-results-index.md).
For the minimum PyTorch knowledge needed to run and debug this project, see
[`docs/10-pytorch-for-track1.md`](docs/10-pytorch-for-track1.md).

Recommended GitHub repository name: **`neural-interfaces26-track1`**.

## Repository boundaries

Commit source code, experiment configurations, environment definitions,
documentation, and small metric summaries. Do not commit datasets, caches,
virtual environments, checkpoints, generated submissions, or the organizer's
nested `competition-kit` clone. Those paths are covered by `.gitignore`.

The organizer repository is cloned independently on each machine from:

```text
https://github.com/neural-interfaces26/2026-competition.git
```

When comparing results between machines, record its Git commit alongside the
experiment. The initial local checkout used commit:

```text
a66bc23d1a0e686b895c093a642b45c74970758b
```

## Local Mac setup

The local machine is suitable for coding, analysis, synthetic Benchopt checks,
and submission packaging. It does not currently expose CUDA or Apple MPS to
PyTorch, so it is not the training machine.

```bash
bash scripts/bootstrap-local.sh
source .venv/bin/activate
cd competition-kit
../.venv/bin/benchopt run tracks/image_decoding \
  --config tracks/image_decoding/starter.yml --no-plot

# Build and validate a synthetic upload package. The dependencies are already
# installed by bootstrap-local.sh, so skip Benchopt's Conda-only installer.
python tools/debug_submission.py --track image_decoding --skip-install
```

## Windows/NVIDIA GPU setup

Clone this project, open PowerShell in its root, and run:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\bootstrap-gpu.ps1
.\.venv\Scripts\Activate.ps1
```
Run the planned NB-007 throughput probe with:

```powershell
python scripts\run_nb007.py
```

The script checks `nvidia-smi`, installs Python 3.12, asks `uv` to select a
PyTorch CUDA wheel compatible with the detected driver, installs the pinned
competition stack, and fails if PyTorch cannot use CUDA.

After setup, validate both the competition interface and NeuralBench:

```powershell
cd competition-kit
..\.venv\Scripts\benchopt.exe run tracks\image_decoding `
  --config tracks\image_decoding\starter.yml --no-plot
..\.venv\Scripts\python.exe tools\debug_submission.py `
  --track image_decoding --skip-install
cd ..
.\.venv\Scripts\neuralbench.exe --help
```

`--skip-install` is intentional. Benchopt 1.10's `install` command requires an
active Conda environment, while this project uses `uv`. The bootstrap scripts
have already installed the same requirements into `.venv`.

## Track 1 data and training

Run all NeuralBench preparation and training commands on the GPU machine. The
Track 1 preparation step computes DINOv2 image embeddings and therefore also
needs a GPU.

Start with the smaller Alljoined-1 dataset:

```powershell
neuralbench eeg image --dataset xu2024alljoined --download
neuralbench eeg image --dataset xu2024alljoined --prepare
neuralbench eeg image --dataset xu2024alljoined -m eegnet --debug
```

Before a real training run, configure `delete_checkpoints_on_exit: false` so
the best checkpoint is retained. Copy the selected checkpoint, its resolved
configuration, metrics, and environment report back to this workspace for
analysis and submission packaging.

Do not download the default THINGS-EEG2 dataset casually: the full NeuralBench
download is roughly 220 GB. Alljoined-1 is the cheaper end-to-end setup check;
Alljoined-1.6M is the closest public match to the sealed Track 1 cohort.

## What moves between machines

Use Git for:

- source and submission code;
- YAML/JSON experiment configurations;
- scripts and notebooks;
- small CSV/Parquet metric summaries; and
- documentation and compute disclosures.

Use a file-transfer service or external drive for:

- model checkpoints and exported weights;
- large prediction arrays; and
- datasets or reusable NeuralBench caches, when transferring them is cheaper
  than recreating them.

Never transfer `.venv`; recreate it with the appropriate bootstrap script.
Never rely on absolute paths copied from the other machine.

## Reproducibility record

For every serious run, record:

- project and competition-kit Git commits;
- dataset and split;
- seed and full resolved configuration;
- package versions and `nvidia-smi` output;
- GPU model, training duration, and approximate compute;
- validation and test metrics; and
- the exact checkpoint used to build the submission.
