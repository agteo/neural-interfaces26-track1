# Experiment records

This folder is the durable record of every meaningful Track 1 experiment.
It is deliberately small and Git-tracked: raw data, caches, checkpoints, and
large prediction files stay outside the repository.

## Files

- `ledger.csv` is one row per completed, failed, or intentionally stopped run.
- `plan.md` defines the current decision sequence and promotion criteria.
- `direction.md` captures the strategic rationale behind the run sequence.
- `templates/experiment.md` is the starting format for each meaningful run.
- `configs/` holds the human-authored configuration used to launch a run and,
  when practical, a copied resolved configuration from NeuralBench.

## Workflow helper

Use the repository-contained helper to create and validate records on either
computer:

```bash
python scripts/experiment_workflow.py new NB-003 "short title" --baseline NB-002
python scripts/experiment_workflow.py validate experiments/configs/NB-003.md
python scripts/experiment_workflow.py list
```

The helper validates structure and ledger consistency. It intentionally does
not infer scientific conclusions or rewrite `direction.md`; use the
`track1-experiment-manager` project skill for the question-and-answer review
before promoting an approach or changing strategy.

## Record a run

Create an experiment ID before launching it, for example `NB-001`. Add its
planned row to `ledger.csv` with `run_status=planned`. After the run, fill in
the actual metrics, duration, hardware, configuration path, Git commit, and
checkpoint reference.

For Track 1, the primary internal metric is normally:

```text
test/full_retrieval/top5_acc_subject-agg
```

This follows the sealed-phase participant-and-image aggregation more closely
than batch-level metrics. Warm-up Codabench scores are useful compatibility
signals, but are not interchangeable with sealed scores.

## What belongs in Git

Commit:

- `ledger.csv` rows;
- launch and resolved configurations;
- scripts or model changes; and
- concise analysis notes.

Do not commit:

- raw datasets and NeuralBench caches;
- `*.ckpt`, `*.pt`, `*.pth`, or `*.joblib` weights;
- prediction arrays, logs, or submission ZIPs; or
- machine-local paths and credentials.

For a retained checkpoint, record a stable external location or transfer ID in
`checkpoint_ref`, plus a checksum if it will be retained for a serious run.
