---
name: track1-experiment-manager
description: Manage Neural Interfaces 2026 Track 1 experiments in this repository. Use when creating, reviewing, completing, or interpreting an NB-XXX experiment record, updating experiments/ledger.csv, or deciding whether a result changes experiments/direction.md.
---

# Track 1 experiment manager

Use this skill only for the experiment-record workflow in this repository.
The source of truth is `experiments/`; datasets, checkpoints, and raw logs do
not belong in Git.

## Start with validation

Before editing an existing experiment, run:

```bash
python scripts/experiment_workflow.py validate experiments/configs/NB-XXX.md
```

Fix structural errors before interpreting results. The validator checks the
experiment-document sections, its matching ledger row, status alignment, and
the completion fields required for a finished run.

To create a new planned experiment and ledger row, run:

```bash
python scripts/experiment_workflow.py new NB-XXX "short title" \
  --baseline NB-YYY
```

Then complete the new Markdown document before a run begins.

## Clarify before recording a result

For a completed or failed run, inspect the experiment document, resolved
configuration, and run output. Ask only for missing information that prevents
a useful record:

- final status and the decision the run was intended to inform;
- dataset, model, seed or seed list, and changed factor;
- primary subject-aggregated Top-5 metric and relevant comparison baseline;
- checkpoint location/checksum if the run is being promoted;
- project and competition-kit commits, GPU, duration, and data provenance;
- whether the submission package was tested or uploaded.

Do not invent a metric, checkpoint path, or claim of reproducibility. Keep
raw logs and large artifacts outside Git.

## Evidence checks before reporting

Treat a metric-name suffix as a label, not self-explanatory metadata. Before
reporting a result or a chance baseline, reconcile it against the retained
artifacts in this order:

1. raw `result.json` / `status.json` for the reported metric;
2. the split or gallery manifest for actual distinct target count;
3. raw warning/log output and, when needed, the callback implementation for
   the metric's semantics; and
4. the resolved configuration and all resume artifact roots for comparability.

If those sources disagree, do not infer an explanation from a name or suffix.
Record the uncertainty, resolve it from raw artifacts or source code, and only
then state a comparison or random-chance reference. When a later check corrects
an earlier report, repair every affected record, ledger note, and human-facing
summary in the same change.

## Update sequence

1. Update the experiment Markdown document with the actual result and a clear
   `promote`, `reject`, or `investigate` decision.
2. Update the matching row in `experiments/ledger.csv` with the same status,
   metrics, provenance, and artifact reference.
3. Run the validator again.
4. Show the user the proposed changes and obtain confirmation before changing
   `experiments/direction.md`.
5. Update `direction.md` only when the result changes the strategic baseline,
   promotes a new approach, rejects a major approach, or changes the next
   experiment. Do not rewrite strategy for routine outcomes.

## Next-experiment readiness

When the user and experiment record align on a concrete next experiment,
prepare its runnable launcher in the same turn unless the user explicitly asks
for planning only. The launcher must encode the record's fixed setup, create a
fresh external artifact directory, preserve the intended checkpoint/metric
policy, and provide a no-training preflight where practical. Validate its
syntax and preflight before handoff. Do not start the experiment; the user owns
manual launch. Keep launchers distinct when their scientific or selection
policies differ rather than silently repurposing an earlier experiment's
script.

For a one-seed score, normally choose `investigate`, not `promote`, unless the
run only verifies mechanics. Promotion of a modeling change generally requires
comparable multi-seed or held-out-setting evidence.

## Interruption-safe training

Every new launcher that trains model parameters must support safe interruption
recovery. It must retain a full-state `last.ckpt` at epoch boundaries and offer
both `--resume <checkpoint>` and a no-training `--resume ... --check-only`
preflight. The preflight verifies the full Lightning state (model, optimizer,
scheduler, epoch, and global step) and the persisted split/experiment identity.

Resume in the original artifact directory unless a launcher intentionally
implements a documented fresh-artifact continuation. Do not overwrite the
original resolved configuration or split manifest. Restore through
`trainer.fit(..., ckpt_path=...)`; skip any preliminary validation that would
otherwise run before the checkpoint is restored. Record the resumed checkpoint,
epoch, and step in the artifact log.

Validation-only retrieval scripts do not need `--resume`, because they do not
perform optimizer updates; they should instead be repeatable from an explicit
source-checkpoint argument.

## Completion

After auditing a completed or failed experiment, proactively state one
evidence-backed next recommendation. Name the proposed experiment, its
decision question, the factor it changes, and the measurement that would
decide it. If the current result only establishes mechanics, say so explicitly
and recommend the smallest comparison that establishes quality. Do not launch
or prepare a new experiment until the user aligns on that concrete proposal,
except where the user has already explicitly asked to prepare it.

After changes, run:

```bash
python scripts/experiment_workflow.py validate experiments/configs/NB-XXX.md
git diff --check
git status --short
```

Commit only documentation, configurations, scripts, and compact metrics.
