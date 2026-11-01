# 01 — Windows GPU setup and NB-001 baseline

This note records how the Windows RTX 4060 Ti machine was prepared, how the
first reproducible baseline is launched, and how its result should be read.

## 1. Repository and environment

The repository root is:

```text
C:\Users\alext\Documents\BCI\neural-interfaces26-track1
```

The environment that belongs to this repository is `.venv` inside that root.
It must not be confused with the old parent-level environment at
`C:\Users\alext\Documents\BCI\.venv`, which used Python 3.13.

The required stack is:

- Python 3.12 (currently 3.12.9)
- NeuralBench 0.4.0
- Benchopt 1.10.0
- Exca 0.5.29
- a CUDA-enabled PyTorch build

Activate and verify it with:

```powershell
cd C:\Users\alext\Documents\BCI\neural-interfaces26-track1
& .\.venv\Scripts\Activate.ps1
python scripts\check_environment.py --require-cuda
```

The verified GPU stack is PyTorch `2.14.1+cu130`, CUDA runtime 13.0, and an
NVIDIA GeForce RTX 4060 Ti with compute capability 8.9.

## 2. Bootstrap and repairs made

`scripts/bootstrap-gpu.ps1` creates a Python 3.12 environment, installs a CUDA
PyTorch wheel, installs the pinned competition packages, checks CUDA, and
clones the competition kit when it is absent.

The installed `uv` was initially version 0.5.4 and did not support the
script's `--torch-backend` option. It was upgraded to 0.13.5. An initial
bootstrap installed CPU-only PyTorch, so PyTorch was replaced with the CUDA
wheel using:

```powershell
uv pip install --python .venv\Scripts\python.exe `
  --reinstall --torch-backend=auto torch torchvision torchaudio
```

That operation selected several invalid or obsolete transitive packages from
the PyTorch index. The affected runtime dependencies were repaired from PyPI:

```powershell
uv pip install --python .venv\Scripts\python.exe `
  --index-url https://pypi.org/simple --reinstall six==1.17.0

uv pip install --python .venv\Scripts\python.exe `
  --index-url https://pypi.org/simple --upgrade `
  boto3 botocore python-dateutil
```

The final environment check passed, and a full `import neuralbench` proceeded
far enough to expose the next Windows-specific issue.

## 3. Windows compatibility launcher

NeuralBench 0.4.0 imports the Unix-only `resource` module. Rather than editing
the installed package, `scripts/run_nb001.py` injects the small part of that
API NeuralBench needs and obtains Windows memory data through `psutil`.

The launcher also makes the experiment requirements explicit:

- selects only seed 33 from NeuralBench's 33/34/35 EEGNet grid;
- sets both model and data-loader seeds to 33;
- sets `delete_checkpoints_on_exit: false`;
- disables Weights & Biases for this local baseline;
- uses one sampled EEG-hour per epoch;
- writes a resolved YAML configuration under the external results directory;
- uses `num_workers: 0` on Windows to avoid repeatedly importing the complete
  scientific stack in ten spawned worker processes.

Changing the worker count affects loading performance, not the dataset split,
model, training samples, seed, loss, or evaluation metric.

## 4. Smoke test

Before the serious run, the two-epoch/five-batch smoke test was launched with:

```powershell
python scripts\run_nb001.py --debug --retry
```

It completed training, restored its best checkpoint, and evaluated the full
test set. Its subject-aggregated Top-5 result was about 2.694%. This is useful
only as an end-to-end mechanics check because the debug run uses five training
batches per epoch and only a five-subject subset.

## 5. What NB-001 trains

NB-001 is the first reproducible EEG-to-image baseline:

- dataset: `Xu2024Alljoined`;
- input: one second of 64-channel EEG sampled at 120 Hz, including a 200 ms
  pre-stimulus interval;
- model: EEGNet, 77,392 trainable parameters;
- output: a 1,536-dimensional vector;
- target: the DINOv2-Giant embedding of the image the participant viewed;
- loss: CLIP-style contrastive loss;
- seed: 33;
- training limit: up to 40 epochs, 1.0 sampled EEG-hour per epoch;
- early stopping: stop after five epochs without validation improvement;
- batch size: 64;
- checkpoint: retain the epoch with the best validation inverse normalized
  rank.

The image split is by filepath, so images assigned to test are not used for
training. The full run resolved to 29,683 training segments, 9,957 validation
segments, and 9,901 test segments across the complete dataset.

## 6. How retrieval evaluation works

The network does not directly output an image filename. It predicts a point in
the same embedding space as the candidate images. At evaluation time, candidate
images are ranked by similarity to the predicted embedding.

The primary metric is:

```text
test/full_retrieval/top5_acc_subject-agg
```

Top-5 accuracy asks whether the true viewed image appears anywhere among the
five highest-ranked candidates. `subject-agg` first combines repeated evidence
within each participant so that participants, rather than raw windows, are the
important evaluation units.

Batch Top-5 values printed during training are much easier because they rank
against only a small batch. They must not be compared with the full-retrieval
Top-5 metric.

## 7. What counts as a good baseline

The historical `Xu2024Alljoined` EEGNet results were:

| Seed | Subject-aggregated full-retrieval Top-5 |
|---:|---:|
| 33 | 2.799% |
| 34 | 3.776% |
| 35 | 4.297% |

NB-001 uses seed 33, so its closest comparison is 2.799%. A result around
2.5–4.5% is a reasonable reproduction band. The main success condition is not
beating seed 35: it is reproducing the complete pipeline while retaining a
checkpoint, resolved configuration, provenance, and metrics that can be loaded
through the Track 1 submission wrapper.

This is a baseline, not a competitive ceiling. It establishes a trustworthy
reference before moving to the hardware-matched `Xu2025Alljoined` dataset and
before testing larger models or augmentation.

## 8. Running and monitoring the full baseline

The full run is launched with:

```powershell
python scripts\run_nb001.py --retry
```

For the current managed run, console output is copied to:

```text
C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-001\training.log
```

Watch it without affecting training:

```powershell
Get-Content C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-001\training.log -Wait
```

Pressing `Ctrl+C` in the log-watching terminal stops only the live tail.

Resolved configurations are stored under timestamped directories such as:

```text
C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-001\<UTC timestamp>\resolved-config.yaml
```

NeuralBench stores the checkpoint and cached result under its UID directory in
`C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results`. After the run, record the exact
checkpoint path and checksum, training duration, primary and secondary metrics,
and final decision in `experiments/configs/NB-001.md` and
`experiments/ledger.csv`.

## 9. What happens after NB-001

After completion:

1. Verify the retained checkpoint exists and can be reloaded.
2. Record the full-retrieval subject-aggregated Top-5 score.
3. Record the inverse-normalized-rank secondary metric and training duration.
4. Test the checkpoint through the competition submission wrapper.
5. Treat this one-seed result as a mechanics/reproducibility baseline.
6. Proceed to NB-002 only after NB-001 is valid and reproducible.
