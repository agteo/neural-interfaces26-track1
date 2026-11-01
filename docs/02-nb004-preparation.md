# 02 — NB-004 preparation: from downloaded archives to a submission baseline

This note explains why NB-004 exists, what was done before it, what is happening
to the THINGS-EEG2 data now, and what remains before we can train and package a
warm-up submission.

## The short version

NB-001 proved that the local Windows and GPU training pipeline works. It cannot
be used directly for the current warm-up submission because it was trained on
64 EEG channels, while the warm-up interface expects 63 EEG channels.

NB-004 keeps the same simple EEGNet baseline and seed but changes the dataset to
`Gifford2022Large`, also known as THINGS-EEG2. This dataset has the required 63
EEG channels. The raw recording files contain one additional stimulus/trigger
channel, so tools may initially report 64 total channels. NeuralBench separates
that trigger channel and supplies the model with the intended 63 EEG channels.

Downloading the archives is only the first part of dataset preparation. The EEG
recordings must also be extracted and converted, the experiment-specific
stimulus images must be obtained, and NeuralBench must generate the image
features used as training targets. Only then can NB-004 training begin.

## What we completed earlier

### 1. Established the correct repository and Python environment

The project root is:

```text
C:\Users\alext\Documents\BCI\neural-interfaces26-track1
```

Its environment is the `.venv` directory inside that repository. We corrected
an earlier accidental use of a parent-level Python 3.13 environment. The
verified project environment uses:

- Python 3.12.9;
- NeuralBench 0.4.0;
- Benchopt 1.10.0;
- Exca 0.5.29;
- PyTorch 2.14.1 with CUDA 13.0;
- NVIDIA GeForce RTX 4060 Ti.

The GPU number changing from GPU 1 to GPU 0 after the driver installation was
not a problem. PyTorch sees one CUDA device, so that device is correctly numbered
zero inside the current environment.

The longer environment setup record is in
[`docs/01-windows-gpu-setup-and-nb001.md`](01-windows-gpu-setup-and-nb001.md).

### 2. Ran NB-001 as an internal baseline

NB-001 trained EEGNet with seed 33 on `Xu2024Alljoined`. Its primary
subject-aggregated full-retrieval Top-5 accuracy was approximately 3.45%.
This demonstrated that training, checkpoint retention, and full retrieval
evaluation work on this machine.

NB-001 is still useful as a reproducibility reference, but its 64-channel model
does not match the 63-channel warm-up input contract. A convolutional model
trained with 64 input channels cannot simply accept a 63-channel tensor: its
learned input-layer shape is different.

### 3. Defined NB-004

NB-004 asks whether we can train an EEGNet checkpoint on the correct 63-channel
data, load it through the competition wrapper, and create a valid warm-up
submission package.

The controlled change from NB-001 is the dataset:

| Setting | NB-001 | NB-004 |
|---|---|---|
| Dataset | `Xu2024Alljoined` | `Gifford2022Large` / THINGS-EEG2 |
| Model | EEGNet | EEGNet |
| Seed | 33 | 33 |
| EEG model input | 64 channels | 63 channels |
| Training limit | Up to 40 epochs | Up to 40 epochs |
| Sampled EEG per epoch | 1 hour | 1 hour |
| Purpose | Internal pipeline baseline | Warm-up-compatible baseline |

The experiment source of truth is
[`experiments/configs/NB-004.md`](../experiments/configs/NB-004.md). Its status is
`running` because data preparation is part of the active experiment workflow;
model training has not started yet.

## What happened during the dataset download

The public EEG release consists of ten large Figshare ZIP files, one per
participant. Together they are about 109 GB compressed. The complete prepared
dataset also needs extracted EEG data, converted recordings, and stimulus
images, so its disk requirement is much larger than the archive total.

NeuralFetch's normal Figshare downloader reads each response into memory before
writing it. For files of roughly 9–13 GB, that creates unnecessary memory and
stability risk on this machine. We added
[`scripts/download_nb004.py`](../scripts/download_nb004.py), which downloads in
8 MB chunks, supports resuming partial downloads, and checks the expected file
size and MD5 checksum before accepting an archive.

All ten EEG archives downloaded successfully.

## Why the disk filled after the download

The stock preparation order is approximately:

1. retain all ten compressed ZIP files;
2. extract all ten participants;
3. convert all extracted NumPy recordings to MNE FIF files;
4. download and extract the image data;
5. remove ZIP files only at the very end.

This temporarily keeps several copies of the same EEG data. The drive reached
zero free space after subjects 1 and 2 had been extracted and subject 3 was
partially extracted. We stopped the downloader before continuing, preserving
the verified archives.

To recover safely, we:

- removed the subject 1 and 2 ZIPs only after confirming their extracted data
  and extraction success markers existed;
- removed the incomplete subject 3 directory so it could be extracted cleanly;
- retained subject 3–10 archives;
- replaced the all-at-once conversion with a subject-at-a-time workflow.

## What is happening now

[`scripts/prepare_nb004_eeg.py`](../scripts/prepare_nb004_eeg.py) is preparing
one participant at a time. For each participant it:

1. extracts that participant's ZIP if needed;
2. finds the eight recordings: train and test for each of four sessions;
3. converts each `raw_eeg_*.npy` recording to MNE's `_raw.fif` format;
4. reopens the FIF without loading it all into memory;
5. verifies the channel count and number of time samples;
6. deletes the source NPY only after that verification passes;
7. confirms that all eight recordings are complete;
8. removes the participant ZIP only after final verification.

Each participant is handled in a fresh Python subprocess. This matters on
Windows because deleted large files can continue occupying disk space while a
process still has a file handle open. Ending the participant subprocess ensures
those handles are released before the next archive is extracted.

The job runs independently of Codex. Its live output is stored outside Git at:

```text
C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-004\prepare-eeg.stdout.log
```

It can be watched with:

```powershell
Get-Content C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-004\prepare-eeg.stdout.log -Wait
```

Pressing `Ctrl+C` while watching this file stops only the log viewer, not the
preparation job. Successful completion is indicated by:

```text
All 10 subjects converted and verified.
```

At the time this document was created, the process was working on subject 7 of
10 and Windows reported approximately 184 GB free.

Warnings that the MNE montage name `standard_1020` is deprecated are not
conversion failures. They come from the installed NeuralFetch implementation
and do not mean that a verified FIF is invalid.

## What comes after EEG conversion

EEG conversion does not yet make the dataset trainable. The remaining sequence
is:

1. Verify all 80 FIF timelines: 10 participants × 4 sessions × train/test.
2. Download and extract the public THINGS-EEG2 training and test stimulus
   bundles from OSF. The licence-gated full THINGS image database is optional
   for this study because its event records point to these local bundles.
3. Run NeuralBench's preparation stage to create or cache the DINOv2 image
   embeddings used as regression/contrastive targets.
4. Run a short NB-004 debug experiment to confirm data loading, 63-channel
   tensors, GPU training, checkpoint saving, and evaluation.
5. Run the full seed-33 NB-004 experiment with up to 40 epochs and early
   stopping.
6. Record the resolved configuration, duration, primary metric, secondary
   metric, checkpoint path, and checkpoint checksum.
7. Load the retained checkpoint through the Track 1 submission wrapper.
8. Test the package locally and create the Codabench upload only if that test
   succeeds.

The intended full training command is:

```powershell
python scripts\run_nb004.py --retry
```

We should not run it until the EEG files, images, and NeuralBench preparation
are complete.

## What is and is not stored in Git

Git should contain the reproducible instructions and compact records:

- the NB-004 experiment document and ledger row;
- the download, preparation, and launch scripts;
- this explanatory document;
- resolved configuration references and compact final metrics.

The following remain outside Git because they are large or machine-specific:

- downloaded archives and extracted dataset files;
- FIF recordings and stimulus images;
- image-feature caches;
- raw logs;
- model checkpoints;
- submission artifacts, unless the competition workflow explicitly calls for
  a small package to be versioned.

This separation lets another person understand and reproduce the experiment
without accidentally committing hundreds of gigabytes of data.

For a field-by-field explanation of the terminal output and final metrics, see
[`docs/03-reading-neuralbench-results.md`](03-reading-neuralbench-results.md).
