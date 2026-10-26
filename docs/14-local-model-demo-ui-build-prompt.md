# Build prompt: local EEG-to-image model demo

Copy the prompt below to the coding agent on the separate computer. This is a
local research/demo tool, not a competition submission system.

---

Build a local, offline-first web application for inspecting and comparing
EEG-to-image retrieval models from the Neural Interfaces 2026 Track 1 project.
The application must let a researcher choose a saved model and a real local EEG
sample, view the EEG waveform and preprocessing metadata, run inference, and
see the retrieved images alongside the true image and rank.

## Context and constraints

- The training repository uses Python, PyTorch, Lightning, NeuralBench, and
  EEGNet now; later it will also include REVE.
- Model checkpoints and datasets are external to Git. Do not assume they are
  present after a clone. Provide explicit configuration for their local paths.
- This is **not** a Codabench submission. It may use normal local packages and
  can expose diagnostic details. It must never use hidden/sealed data.
- Do not retrain models or alter checkpoints. Inference must use
  `torch.no_grad()` and read-only model loading.
- Work on Windows and NVIDIA CUDA when available, but provide a CPU fallback.

## Preferred stack

- Backend: Python 3.12, FastAPI, Uvicorn, Pydantic, PyTorch.
- Frontend: React + TypeScript + Vite.
- Charts: Plotly.js or ECharts for zoomable EEG traces; use a simple grid of
  image cards for retrieval results.
- Keep backend and frontend in separate `backend/` and `frontend/` directories.
  Include a one-command development launcher and clear README instructions.

## Required model registry

Implement a local `models.json` registry rather than hard-coding paths. Each
entry must contain:

```json
{
  "id": "nb009-eegnet-seed33",
  "label": "NB-009 EEGNet, seed 33",
  "architecture": "EEGNet",
  "checkpoint_path": "C:/path/to/best.ckpt",
  "resolved_config_path": "C:/path/to/resolved-config.yaml",
  "dataset_root": "C:/path/to/Xu2025Alljoined",
  "device": "cuda",
  "preprocessing_source": "resolved-config",
  "notes": "validation-selected epoch 37"
}
```

Support future entries for REVE without forcing them through EEGNet
preprocessing. Load architecture, sampling rate, channel layout, epoch window,
filters/scaler/clamp, and output dimension from the resolved configuration or a
model-specific adapter. Fail clearly if an adapter has not been implemented.

## Required views

### 1. Model and data selection

- Model dropdown populated from `models.json`.
- Dataset/sample selector with subject, session/timeline, image ID, and split.
- Search/filter by subject and image ID.
- An obvious “demo fixture” mode with synthetic EEG and placeholder images, so
  the UI can be developed without the real dataset.

### 2. EEG inspection

- Show the selected epoch as stacked, labeled channel traces with time in
  seconds and amplitude units clearly displayed.
- Permit zoom, pan, channel toggle, and a 32-channel montage/grid view when
  channel positions are available.
- Show an always-visible preprocessing summary: input sampling rate, window,
  resampling, filter/notch, scaling, clamp, and channel ordering.
- Show warnings when incoming data does not match a model's required channel
  names, sampling rate, or epoch length. Never silently reshape data.

### 3. Retrieval result

- A `Run inference` button calls the backend.
- Display the true stimulus image prominently, then Top-1, Top-5, and Top-20
  retrieved images with rank and similarity score.
- Clearly mark the true image wherever it appears and state its exact rank.
- Show whether Top-1 and Top-5 were correct.
- Provide a compact table of the model's predicted 1,536-dimensional embedding
  summary (norm, mean, standard deviation) and target-embedding similarity;
  do not attempt to render all 1,536 numbers by default.
- Include an optional “compare models” mode that runs two registered models on
  the exact same already-validated EEG epoch and compares true-image rank and
  Top-5 overlap.

### 4. Provenance and safety panel

- Show checkpoint SHA-256, config path/hash, model architecture, selected
  device, package versions, and whether inference used a fixture or real data.
- Show an explicit `Evaluation only — no training or submission` label.
- Log each local inference request to a small local JSONL file containing only
  model ID, sample ID, timestamp, and result rank; do not log raw EEG arrays.

## Backend API

Use documented FastAPI endpoints, for example:

```text
GET  /api/health
GET  /api/models
GET  /api/models/{id}/metadata
GET  /api/samples?model_id=...&subject=...&split=...
GET  /api/samples/{sample_id}/eeg
POST /api/infer {"model_id":"...", "sample_id":"..."}
POST /api/compare {"model_ids":["...","..."], "sample_id":"..."}
```

The inference response must include preflight compatibility results, channel
names, time axis, true-image ID/path, true rank, Top-K entries, and provenance.
Use a server-side cache for loaded models, but expose a safe `clear cache`
operation only in local development.

## Model loading requirements

- Start with an EEGNet adapter that loads the retained NB-009 Lightning
  checkpoint correctly. Strip/check key prefixes deliberately and verify the
  output is `(batch, 1536)` before serving requests.
- Use the exact preprocessing in the run's `resolved-config.yaml`; do not use
  generic defaults.
- Add a REVE adapter interface, but implement it only after REVE checkpoint
  compatibility has been proven. Its preprocessing must remain independent
  because REVE expects different sampling/channel handling.
- Unit-test checkpoint loading, shape validation, and a deterministic fixture
  inference. Do not claim a real checkpoint works unless an integration test
  was actually run with that checkpoint and local data.

## Deliverables

1. Working backend and frontend source.
2. `models.example.json` and fixture data; do not commit real checkpoints,
   datasets, or licensed stimuli.
3. README with Windows setup, CUDA/CPU operation, environment variables, and
   how to register NB-009 or a future REVE model.
4. Automated tests for API health, model-registry validation, fixture retrieval,
   and incompatible-channel errors.
5. A short architecture note explaining the adapter boundary between EEGNet,
   REVE, preprocessing, and retrieval-gallery code.

Begin by implementing fixture mode and the model registry. Then add the EEGNet
adapter and verify it with one copied local checkpoint/data sample. Keep the
application small, legible, and focused on trustworthy inference inspection.

---
