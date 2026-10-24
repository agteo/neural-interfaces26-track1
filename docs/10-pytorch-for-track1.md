# 10 — PyTorch for this Track 1 project

This guide explains where PyTorch fits into the EEG-to-image experiments, the
small set of concepts needed to work effectively, and the commands that are
safe and useful in this repository. It is not a general deep-learning course.

## The short version

PyTorch is the numerical and neural-network engine underneath NeuralBench. In
our runs it:

1. represents EEG batches, target image embeddings, model parameters, and
   predictions as tensors;
2. runs EEGNet on the NVIDIA GPU;
3. calculates the contrastive loss;
4. computes gradients automatically;
5. lets AdamW update the model parameters;
6. evaluates retrieval metrics; and
7. serializes trained state into `best.ckpt`.

We normally do not write the PyTorch training loop ourselves. The project
runner builds a NeuralBench configuration, NeuralBench constructs the data and
model, and PyTorch Lightning manages training and checkpoint selection. PyTorch
does the tensor computation underneath all of those layers.

```text
scripts/run_nbXXX.py
        ↓
NeuralBench configuration and experiment
        ↓
PyTorch Lightning training lifecycle
        ↓
PyTorch tensors, modules, gradients, optimizer, and CUDA
        ↓
NVIDIA GPU
```

## What happens during one training step

Conceptually, every training step looks like this:

```python
prediction = model(eeg_batch)
loss = loss_function(prediction, image_embedding_batch)
loss.backward()
optimizer.step()
optimizer.zero_grad()
```

Lightning and NeuralBench perform these operations for us. Understanding them
is still useful:

- `model(...)` is the forward pass.
- `loss` measures how poorly EEG predictions align with the correct image
  embeddings.
- `backward()` uses automatic differentiation to calculate one gradient for
  every trainable parameter.
- `optimizer.step()` changes the parameters using those gradients.
- `zero_grad()` clears accumulated gradients before the next update.

An epoch is one configured pass through the sampled training work. A batch is
the smaller group processed in one step. Our matched baseline uses batches of
64 and up to 40 epochs.

## The tensors that matter here

A tensor is a multidimensional numerical array, similar to a NumPy array but
with GPU support and gradient tracking.

The important conceptual shapes are:

```text
EEG input:              (batch, channels, time samples)
Predicted embedding:    (batch, 1536)
Target DINOv2 embedding:(batch, 1536)
```

For the matched Xu2025 baseline, the EEG has 32 channels. A one-second input at
120 Hz contains 120 time samples, so an illustrative batch shape is
`(64, 32, 120)`. Do not hard-code that shape into reusable code without first
checking the active dataset and configuration: NB-001 and NB-004 use different
channel counts.

Three tensor properties explain many failures:

- **shape**: dimensions must match what the model and loss expect;
- **dtype**: training here normally uses 32-bit floating point (`float32`);
- **device**: tensors involved in one operation must generally be on the same
  device, such as CPU or `cuda:0`.

A quick inspection pattern is:

```python
print(tensor.shape, tensor.dtype, tensor.device)
```

## Model, loss, and optimizer

### Model

A PyTorch model is an `nn.Module`. It owns trainable parameter tensors and
defines how an input becomes an output. EEGNet maps an EEG epoch to a
1,536-dimensional vector intended to align with the image's DINOv2 embedding.

The parameter count describes size, not quality. NB-002 and NB-003 each used
76,880 trainable parameters. A model with more parameters can still generalize
worse, overfit, or exceed the competition's inference budget.

### Loss

The matched baseline uses a CLIP-style contrastive loss. It rewards an EEG
prediction for being more similar to its correct image embedding than to other
image embeddings in the batch.

This makes batch size scientifically meaningful: a larger batch changes the
number of contrastive negatives, not only memory use or speed. If batch size is
changed, record it as an experimental variable and consider whether learning
rate also needs controlled adjustment.

### Optimizer and scheduler

The baseline uses AdamW with a learning rate of `0.0001`, weight decay of
`0.05`, and a OneCycleLR schedule. The optimizer determines how gradients
change parameters; the scheduler changes the learning rate over training.

Do not casually change the optimizer, learning rate, weight decay, scheduler,
and model in one run. Each can affect the result, making the experiment
impossible to interpret.

## Training mode versus evaluation mode

PyTorch modules can behave differently during training and evaluation, notably
for dropout and batch normalization:

```python
model.train()  # training behavior
model.eval()   # evaluation behavior
```

Evaluation should also avoid building gradient graphs:

```python
model.eval()
with torch.inference_mode():
    prediction = model(eeg_batch)
```

NeuralBench and the submission wrapper should manage this. If we later write a
custom evaluation or submission wrapper, forgetting `model.eval()` is a common
source of inconsistent predictions.

## CUDA: how PyTorch uses the GPU

CUDA is NVIDIA's GPU-computing platform. A CUDA-enabled PyTorch build sends
tensor operations to the GPU when both the model and input tensors are placed
there.

Before a serious run, use the repository check:

```powershell
python scripts\check_environment.py --require-cuda
```

For a direct PyTorch check:

```powershell
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

During training, inspect utilization in another PowerShell window:

```powershell
nvidia-smi
```

Zero GPU utilization is not automatically a failure. Dataset download,
timeline parsing, CPU preprocessing, and cache construction can occur before
GPU-heavy feature extraction or training. A more concerning pattern is zero
utilization combined with no changing cache files, no terminal activity, and
no active Python process.

## Checkpoints and `state_dict`

A checkpoint is a serialized snapshot of training state. Our retained
`best.ckpt` files are produced through Lightning and contain at least:

- the model `state_dict`, which maps parameter names to tensors;
- the selected epoch and global step; and
- Lightning loop state needed by its checkpoint format.

The checkpoint selected as “best” is based on the configured validation
monitor, not necessarily the final epoch. Always record both the checkpoint
path and its SHA-256 checksum.

Inspect metadata only from a checkpoint you created or trust:

```powershell
python -c "import torch, sys; c=torch.load(sys.argv[1], map_location='cpu', weights_only=False); print(c.keys()); print('epoch:', c.get('epoch')); print('global_step:', c.get('global_step'))" "C:\path\to\best.ckpt"
```

`torch.load` relies on Python serialization and can execute code from a
malicious file. Never load an untrusted checkpoint. A checksum proves file
identity, not safety or authorship.

To calculate the checksum without loading the checkpoint:

```powershell
Get-FileHash -Algorithm SHA256 "C:\path\to\best.ckpt"
```

## Reproducibility and random seeds

A seed controls pseudorandom choices such as initialization, sampling, batch
order, and dropout. It does not guarantee that every GPU run will be bitwise
identical. CUDA kernels, library versions, and hardware can introduce further
nondeterminism.

For this project, reproducibility means recording enough information to rerun
and interpret an experiment:

- project and competition-kit commits;
- PyTorch, CUDA, NeuralBench, and related package versions;
- GPU model;
- resolved configuration;
- dataset and split;
- seed;
- checkpoint and checksum; and
- final metrics and training duration.

Seeds 33, 34, and 35 are controlled replications. We compare their mean and
spread rather than selecting whichever seed happened to score highest.

## Memory: what to know

GPU memory is mainly consumed by model parameters, intermediate activations,
gradients, optimizer state, and batch data. If a run fails with CUDA
out-of-memory:

1. confirm no unrelated process is occupying the GPU with `nvidia-smi`;
2. record the failure before changing anything;
3. reduce only one relevant factor, usually batch size;
4. understand that changing batch size also changes contrastive learning; and
5. do not treat the modified run as directly identical to the baseline.

`torch.cuda.empty_cache()` can release unused cached allocations to PyTorch's
allocator, but it does not fix tensors that are still referenced and does not
make an oversized training configuration scientifically equivalent.

## Warnings encountered in this project

### `triton not found`

The warning about Triton and FLOP counting means a particular FLOP-counting
path is unavailable. It has not prevented the current EEGNet experiments from
training. Do not install or change the environment solely to silence it unless
we establish that a future model requires Triton.

### Deprecated montage name

The `standard_1020` montage warning comes from a dependency and announces a
future MNE change. It is not a current training failure. Preserve the pinned
environment during the baseline series rather than changing dependencies in
the middle of the comparison.

### `No module named resource`

Python's `resource` module is Unix-specific. NeuralBench imports it, so its
plain Windows CLI can fail. The `run_nbXXX.py` scripts install a small Windows
compatibility shim before importing NeuralBench. This is an operating-system
compatibility issue, not a CUDA or tensor failure.

### `No module named pip`

The virtual environment is managed with `uv` and may not contain the `pip`
module. Install a required package into the environment with:

```powershell
uv pip install --python .\.venv\Scripts\python.exe "package-name"
```

Do not upgrade PyTorch or the pinned experiment stack casually. A dependency
change between seeds can invalidate an otherwise controlled comparison.

## How to use PyTorch effectively in this project

### Before a run

1. Pull the expected Git commit.
2. Activate `.venv`.
3. run `python scripts\check_environment.py --require-cuda`;
4. confirm the experiment changes one declared variable;
5. check that checkpoint deletion is disabled; and
6. preserve the resolved configuration printed at launch.

### During a run

1. Watch terminal progress and `nvidia-smi` without interrupting the process.
2. Distinguish CPU cache preparation from GPU training.
3. Do not start another GPU-heavy job concurrently.
4. Record the first real traceback if the process fails; warnings above it may
   be unrelated.

### After a run

1. Confirm the job result reports success.
2. Confirm `best.ckpt` exists.
3. record the best epoch, metrics, duration, parameter count, and peak memory;
4. hash the checkpoint;
5. update the experiment record and ledger; and
6. compare means across matched seeds before promoting a change.

## What you do not need to learn yet

You do not need to implement custom CUDA kernels, distributed training,
low-level autograd functions, or a complete training framework to run the
current experiments. The highest-value knowledge now is:

- reading tensor shapes, dtypes, and devices;
- understanding forward pass, loss, gradients, and optimizer steps;
- distinguishing training from evaluation mode;
- checking CUDA availability and memory;
- treating checkpoints safely; and
- designing controlled experiments around seeds and configuration changes.

Learn deeper PyTorch APIs when a concrete experiment requires a custom model,
loss, augmentation, or inference wrapper. Until then, preserving controlled
comparisons is more valuable than writing more training machinery.

## Minimal command reference

```powershell
# Activate the environment
.\.venv\Scripts\Activate.ps1

# Verify Python, PyTorch, CUDA, GPU, and pinned project packages
python scripts\check_environment.py --require-cuda

# Show GPU processes and memory
nvidia-smi

# Print PyTorch and CUDA information
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"

# Run the current planned experiment
python scripts\run_nb005.py --retry

# Hash a retained checkpoint
Get-FileHash -Algorithm SHA256 "C:\path\to\best.ckpt"
```
