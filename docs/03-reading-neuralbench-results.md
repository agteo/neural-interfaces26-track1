# 03 — How to read NeuralBench training output and experiment results

This guide is a practical reference for reading EEG-to-image NeuralBench runs.
It focuses on the configuration used by NB-004, but the same reasoning applies
to later experiments. The goal is to build intuition without overreacting to a
single noisy number on the progress bar.

## The mental model

The model receives a short EEG segment recorded around an image presentation.
It predicts a vector in the same embedding space as the image's DINOv2 vector.
Evaluation ranks candidate images by similarity to the predicted vector.

There are therefore three different questions during a run:

1. **Is the pipeline functioning?** Data loads, tensor shapes agree, the GPU is
   used, losses are finite, and checkpoints are written.
2. **Is the model learning?** Training loss generally improves and validation
   retrieval metrics rise above their initial values without immediately
   diverging.
3. **Does the retained model retrieve images well?** After training, the best
   validation checkpoint is evaluated against the full test gallery. This is
   the result used to compare experiments.

Progress-bar metrics mostly address the first two questions. Final
`test/full_retrieval/...` metrics address the third.

## The stages visible in raw output

### 1. Configuration and preparation

At launch, `scripts/run_nb004.py` prints a resolved configuration path and the
full configuration. Read this as the experiment's receipt. Important fields
for NB-004 are:

```text
seed: 33
data.study.source.name: Gifford2022Large
data.batch_size: 64
data.neuro.frequency: 120.0
data.start: -0.2
data.duration: 1.0
brain_model_config.name: EEGNet
brain_model_output_size: 1536
trainer_config.n_epochs: 40
max_neuro_hours_per_epoch: 1
delete_checkpoints_on_exit: false
```

The resolved configuration is more authoritative than what we intended to run:
it records what NeuralBench actually received.

The program may then spend substantial time loading timelines, filtering and
resampling EEG, or generating DINOv2 image embeddings. This can use the GPU
without printing epoch counters. It is preparation, not a hang, if CPU/GPU
activity and cache timestamps continue changing.

Warnings are not automatically failures. For example, the MNE warning about
the deprecated `standard_1020` montage name does not invalidate the data. A
Python traceback, `RuntimeError`, CUDA out-of-memory message, missing file, or a
process exit without a result is a failure that needs investigation.

### 2. Initial validation

NB-004 uses `validate_before_training: true`. NeuralBench may run validation
before epoch 0 to establish a starting point. This explains why validation
output can appear before any training epoch.

The initial value is useful as a sanity check, not as the baseline experiment
result. An untrained retrieval model is expected to look close to chance.

### 3. Training epochs

An epoch is one pass through the configured training budget, not necessarily
the entire dataset. NB-004 caps each epoch at one sampled EEG-hour through:

```text
max_neuro_hours_per_epoch: 1
```

The full run permits up to 40 epochs. Early stopping can finish sooner if the
monitored validation metric fails to improve for five epochs.

Useful progress-bar fields include:

- `Epoch X/39`: zero-based epoch position. `0/39` is the first of at most 40.
- batch progress such as `12/56`: batches processed in the current loop;
- `train/loss_step`: loss for a recent training batch and therefore noisy;
- `train/loss_epoch`: loss summarized across the epoch, when displayed;
- `val/loss`: contrastive validation loss;
- `val/batch_inv_norm_rank_mean`: the checkpoint-selection metric;
- `val/batch_top5_acc`: Top-5 retrieval inside validation batches.

Do not judge a run from one step. Look for the direction across several epochs.

## What the metrics mean

### Loss

`train/loss` and `val/loss` measure the contrastive objective being optimized.
Lower is generally better **within the same configuration**, but the absolute
number is not intuitive and should not be compared across different batch
sizes, losses, target embeddings, or datasets.

A healthy pattern is training loss improving while validation retrieval also
improves. Training loss improving while validation degrades is a sign of
overfitting. A completely flat loss may indicate a weak learning signal, an
incorrect learning rate, frozen parameters, or simply too little training.

Loss is not the competition score.

### Batch Top-5 accuracy

`batch_top5_acc` asks whether the correct target is among the five best matches
inside a small batch. This is an easier problem than searching the full test
gallery. Its chance level is roughly `5 / batch_size`, and duplicated targets
or aggregation details can change that reference.

For a batch size of 64, the simple chance reference is about 7.8%. A high batch
Top-5 value can coexist with a modest full-retrieval Top-5 value. Never compare
`batch_top5_acc` directly with `test/full_retrieval/top5_acc_subject-agg`.

### Inverse normalized rank

Inverse normalized rank converts the correct image's position into a value
between 0 and 1:

```text
1 - rank / (retrieval_set_size - 1)
```

- `1.0`: correct image ranked first;
- about `0.5`: random retrieval on average;
- `0.0`: correct image ranked last.

The mean form is also interpretable as retrieval AUC in this single-correct-item
setting. Small changes around 0.5 can matter, but a single seed is noisy.

NB-004 retains the checkpoint with the highest:

```text
val/batch_inv_norm_rank_mean
```

This is a validation batch metric used for model selection. The final
`test/full_retrieval/inv_norm_rank_mean_subject-agg` is more informative for
reporting generalization.

### Pearson correlation

`batch_pearson_corr` measures whether dimensions of predicted image embeddings
move with the corresponding target dimensions. Higher is better; zero indicates
little linear relationship and negative values indicate anticorrelation.

It is a useful diagnostic, but retrieval rank and Top-5 accuracy are closer to
the actual task objective.

## Full retrieval and aggregation suffixes

After training, NeuralBench restores the best validation checkpoint and runs
the test set. The important prefix is:

```text
test/full_retrieval/
```

This means predictions are ranked against the collected test gallery rather
than only against the current mini-batch.

The suffix explains how repeated EEG evidence is combined:

- no suffix: score every prediction separately;
- `instance-agg`: average all predictions for the same image before ranking;
- `subject-agg`: average repetitions for the same image within each subject
  before ranking, preserving subject-specific evidence.

Our primary experiment metric is:

```text
test/full_retrieval/top5_acc_subject-agg
```

It asks: after combining a participant's repeated observations of an image, is
the true image among the five highest-ranked candidates?

If the gallery contains `N` unique images, a simple random Top-5 reference is
`5 / N`, and random Top-1 is `1 / N`. Always check the effective retrieval-set
size before interpreting a percentage. NeuralBench may also print metrics with
a suffix such as `_size=250`; those use the specified subset size and should be
compared only with results using the same size.

## How to read the end of a successful run

A successful run should leave evidence of all of the following:

1. Training ended normally or through early stopping.
2. A `Best epoch: ...` message identifies the selected checkpoint epoch.
3. The best checkpoint was restored for testing.
4. Full-retrieval metrics were printed or stored.
5. `best.ckpt` exists because checkpoint deletion is disabled.
6. `job.pkl` contains a successful result dictionary.

The result dictionary also records:

- `training_time_s`: model fitting time, excluding much of data preparation;
- `peak_gpu_memory_mb`: maximum PyTorch-allocated GPU memory during fitting;
- `peak_cpu_memory_mb`: peak process memory according to the platform;
- `n_trainable_params`: parameters changed by optimization;
- `n_total_params`: all parameters in the trained model.

For the final NB-004 record, we will capture the primary and secondary metrics,
best checkpoint path and SHA-256 checksum, best epoch, duration, resolved
configuration, software/Git provenance, and package-validation outcome.

## A practical interpretation checklist

### While it is running

Ask:

- Is the correct dataset and seed shown in the resolved configuration?
- Are values finite, with no `nan` or `inf`?
- Is CUDA being used?
- Does training loss improve over multiple epochs?
- Does validation inverse normalized rank improve or at least remain stable?
- Is validation getting worse while training keeps improving?
- Has early stopping triggered, or is the 40-epoch limit reached?

Avoid:

- treating one batch spike as a trend;
- comparing batch Top-5 with full-retrieval Top-5;
- choosing a model based on test metrics;
- comparing experiments that changed several factors at once.

### After it finishes

Ask:

- Did it restore the best validation checkpoint?
- What was the primary subject-aggregated full-retrieval Top-5?
- What was the subject-aggregated inverse normalized rank?
- How large was the gallery?
- How does the result compare with a matching seed and dataset?
- Does the checkpoint load through the submission wrapper?
- Is this one seed, or evidence replicated across seeds?

## Example: what the NB-004 debug result told us

The short NB-004 debug run used two epochs, five training batches per epoch,
and only six timelines. It produced:

```text
test/full_retrieval/top5_acc_subject-agg = 0.03
test/full_retrieval/top1_acc_subject-agg = 0.005
test/full_retrieval/inv_norm_rank_mean_subject-agg = 0.4965
retrieval subset size = 250
```

This does **not** establish model quality. The inverse normalized rank is near
the random expectation of 0.5, which is unsurprising after only ten training
batches. The useful conclusion was mechanical: 63-channel loading, GPU
training, checkpoint saving/restoration, and full-retrieval evaluation all
worked end to end.

The full NB-004 run is the first result suitable for recording as the actual
experiment. Even then, seed 33 alone is normally an `investigate` result rather
than enough evidence to promote a modeling change.

## Where the artifacts live

Human-readable launch configurations are under timestamped directories:

```text
C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\NB-004\<timestamp>\resolved-config.yaml
```

NeuralBench's cached result and retained checkpoint live under a long UID
directory below:

```text
C:\Users\alext\Documents\BCI\neural-interfaces26-track1\results\neuralbench.main.Experiment.run,1\...
```

Typical files are:

- `best.ckpt`: selected checkpoint;
- `job.pkl`: status and final result dictionary;
- `config.yaml`: completely expanded runtime configuration;
- `uid.yaml` and `full-uid.yaml`: cache identity and reproducibility metadata.

These large or machine-specific artifacts stay outside Git. The experiment
document and ledger store compact references, checksums, metrics, and decisions.

## Building intuition across experiments

For every run, write a prediction before looking at the result:

1. What changed from the baseline?
2. Which metric should move, and why?
3. What observation would reject the idea?
4. What is the chance reference?
5. Is the evidence from one seed or several?

Then compare the prediction with the outcome. Over time, the most useful
intuition comes less from memorizing individual scores and more from recognizing
repeatable patterns across matched datasets, seeds, and evaluation protocols.
