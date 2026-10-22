# EXPERIMENT-ID — short descriptive title

Status: planned | running | completed | rejected

- Date started: YYYY-MM-DD
- Date completed: YYYY-MM-DD
- Project Git commit: `<commit>`
- Competition-kit commit: `<commit>`
- Baseline experiment: `NB-XXX` or `none`

## Decision question

What single decision will this run inform?

## Hypothesis

What do you expect to happen, and why?

## One change from baseline

Describe the one intentional difference. State `none` for a first baseline.

## Fixed setup

- Task:
- Dataset:
- Split / validation protocol:
- Model:
- Seeds:
- Primary metric:
- Training budget:
- Checkpoint retention:

## Launch plan

Configuration: `experiments/configs/EXPERIMENT-ID.*`

```bash
# Exact launch command or script
```

Hardware:

## Results

| Seed | Primary metric | Secondary metric | Training time | Checkpoint reference |
|---:|---:|---:|---:|---|
| | | | | |

Mean and spread:

## Decision

Choose one: promote | reject | investigate

Reason:

## Reproducibility and artifacts

- Resolved configuration:
- Checkpoint location and checksum:
- Dataset provenance:
- Compute estimate:
- Submission package test:

## Notes

Errors, surprises, caveats, or follow-up ideas. Keep raw logs outside Git and
link only the useful summary here.
