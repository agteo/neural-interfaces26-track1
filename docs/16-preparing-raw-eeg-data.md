# Preparing raw EEG data for image-decoding experiments

This note is a practical starting point for preparing a future raw EEG dataset
without overwriting the original recordings. It is not a clinical protocol.

## Keep the raw data intact

Store original recordings and event-marker files read-only where practical.
Create processed derivatives in a separate location, with a machine-readable
record of the software versions, channel names, sampling rate, filter settings,
reference, rejected channels, and event-selection rules.

## Confirm the recording structure

Before training a model, identify:

- sampling rate in Hz;
- EEG channel names, positions/montage, reference and units;
- image-event markers and their timestamps;
- the image identity associated with every marker;
- participant/session/run identifiers; and
- missing, saturated, disconnected, or unusually noisy channels.

The raw data should be partitioned by participant, session and image before
model selection. Keep test participants and test images out of every fitting,
normalization and tuning decision.

## Identify power-line noise before removing it

Electrical mains frequency depends on location and equipment:

| Electrical environment | Typical line frequency |
|---|---:|
| Singapore, much of Europe and Asia | 50 Hz |
| United States and Canada | 60 Hz |

Inspect a power spectral density plot on representative clean and noisy runs.
A narrow, prominent peak near the local mains frequency is evidence for a
notch filter. Do not remove frequencies blindly: a notch also attenuates real
EEG activity in its narrow stop band.

When warranted, apply the notch to EEG channels before later resampling. For
example, with MNE:

```python
# Work on a copy or write to a separate derivative file.
raw_clean = raw.copy().notch_filter(freqs=[50], picks="eeg")
```

For 60 Hz contamination, use `freqs=[60]`. Higher harmonics (for example 100
or 120 Hz) should be considered only when the sampling rate supports them and
the spectrum shows a meaningful corresponding peak. Compare before/after
spectra and retain the pre-filter data. See the [MNE filtering and resampling
tutorial](https://mne.tools/stable/auto_tutorials/preprocessing/30_filtering_resampling.html).

## A defensible preprocessing order

The exact settings must be tuned to the acquisition system and scientific
question, but a common order is:

1. Load the raw recording and validate channel metadata and event markers.
2. Mark bad channels/runs; do not silently drop them without recording why.
3. Inspect line-noise and artifact spectra.
4. Apply line-noise and band-pass filters appropriate for the study.
5. Re-reference EEG using a predeclared method.
6. Resample only after filtering, if a model requires a particular sampling
   rate.
7. Extract fixed event-aligned windows, for example -0.2 to +0.8 seconds around
   each image onset.
8. Apply baseline correction or per-channel scaling using training data only.
9. Persist split manifests and processed-data provenance.

## Quality checks before training

- Plot several raw and processed channels from each participant.
- Plot spectra before and after line-noise removal.
- Count usable image trials by participant, session, image and split.
- Confirm that every EEG window maps to the intended image embedding.
- Check that train/validation/test splits are disjoint according to the
  intended generalization claim.
- Run a small loader-only test before committing to a long GPU run.

## Important distinction

Sampling rate, image-presentation rate and electrical mains frequency are
different quantities. For example, an EEG system may sample at 256 Hz, images
may appear at 5 Hz, and power-line noise may occur at 50 Hz. Changing one does
not change the others.
