# Findings after NB-005 and the next experiment path

This note is a plain-language summary of the experiments run after the
three-seed, matched-data EEGNet baseline (`NB-002`, `NB-003`, `NB-005`). It is
an overview only; the experiment records in `experiments/configs/` remain the
authoritative source for exact configurations, metrics, and artifacts.

## Starting point

The baseline used EEGNet on the public 32-channel `Xu2025Alljoined` data. Its
three seed scores were 2.70%, 2.65%, and 3.025% subject-aggregated Top-5
retrieval accuracy, for a mean of 2.792%. The retrieval gallery has 200 images,
so random Top-5 retrieval is 2.5%.

These runs were useful as a repeatable reference, but they had only 2,280
optimizer updates each—about 0.137 pass through the training data. They also
share participants between train, validation, and test. Thus they support
controlled local comparisons, not a claim of transfer to the sealed cohort's
unseen participants.

## What the follow-up experiments found

| Experiment | Question | Finding | Decision |
|---|---|---|---|
| NB-006 | Was the original seed-33 baseline reproducible, and was it still learning? | It completed 40 epochs/2,280 updates. Validation rank rose modestly from 0.4995 to about 0.5088, while validation loss was nearly flat. Test Top-5 was 3.125%. | Investigate more training exposure; do not treat this one seed as a new model win. |
| NB-007 | Would four DataLoader workers use the GPU better and shorten the run? | It first ran out of RAM when validation workers spawned. The repaired training-workers-only version completed but averaged 274 s/epoch, about 46% slower than NB-006's 187 s. | Reject this four-worker profile. Keep zero workers for stable local work. |
| NB-008 | Does much more exposure help soon enough to justify a full run? | Five epochs at ten window-hours per epoch reached validation rank 0.5124, above the predeclared NB-006 comparison value of 0.5088. Test was intentionally not run. | Gate passed; run a full confirmation. |
| NB-009 | Does the high-exposure gain persist through a full 40-epoch seed-33 run? | It completed 22,520 updates, selected epoch 37 by validation rank, and reported 10.975% subject-aggregated Top-5 on the same 200-image gallery as NB-006. | Exposure is strongly promising; repeat before promotion. |
| NB-010 | Can the local machine run pretrained REVE safely? | Planned two-epoch, five-batch frozen-backbone smoke test, with no test phase. | A readiness check only; it makes no quality claim. |

## What this means in simple terms

The early baseline probably did not give EEGNet enough chances to learn: it
saw only a small fraction of the available training examples. NB-008 gave a
small but encouraging signal that more exposure helps. NB-009 confirmed that
the validation improvement lasts through a proper full run and reported a
directly comparable 200-image test result.

The laptop's limiting resource is not the GPU's raw memory or temperature.
EEGNet is small, while data preparation and validation are comparatively
expensive. Windows DataLoader workers duplicate large state in separate
processes, which consumed scarce CPU RAM and made full epochs slower. GPU
utilisation around 20% therefore does not by itself mean that changing the
model or adding workers will improve end-to-end time.

## Agreed next-model direction: REVE

REVE is a pretrained EEG model: it already learned general EEG features from
many public recordings. The first planned REVE test freezes that pretrained
backbone and trains only a small new image-prediction head. This is a safe,
cheap way to ask whether REVE's existing features help our task.

It is important to separate the possible stages:

```text
NB-010: can REVE run here at all?
    -> short frozen-REVE validation gate
    -> full seed-33 confirmation if the gate helps
    -> seeds 34 and 35 plus participant/image holdout
    -> optional LoRA or full fine-tuning only if justified
```

Fine-tuning all of REVE is possible later, but it is not the first test. It
costs more time and makes a future submission harder to package and reproduce.
A gain from one seed remains a lead to investigate, not a promoted final model.

## Submission and reproducibility guardrails

- Public pretraining is allowed when the datasets' licences permit competition
  use, but every external corpus and a compute estimate must be declared.
- Never use sealed evaluation data for training or selection.
- A NeuralBench checkpoint is not itself a contest submission. The final ZIP
  must include weights and a self-contained `submission.py` that recreates the
  model and preprocessing using only the evaluation worker's installed
  packages.
- The inference package must complete within the competition's one-A100,
  80-minute limit.
- Retain checkpoints, resolved configuration, curves, data/split manifests,
  and source provenance from each serious candidate.

## Practical operating rules

1. Do not modify a run already in progress.
2. Use `num_workers=0` for the comparison-grade local profile.
3. Test any speed adjustment (for example, two training workers) in its own
   short timing experiment, with zero validation workers, before adopting it.
4. Use validation—not test metrics—to decide whether a short experiment earns
   a longer run.
5. Compare new models on the same dataset, split, seed, budget, and metric.

## Detailed records

- [NB-006 experiment record](../experiments/configs/NB-006.md)
- [NB-007 experiment record](../experiments/configs/NB-007.md)
- [NB-008 experiment record](../experiments/configs/NB-008.md)
- [NB-009 experiment record](../experiments/configs/NB-009.md)
- [NB-010 experiment record](../experiments/configs/NB-010.md)
- [REVE strategy and submission note](../experiments/reve-strategy-2026-10-25.md)
- [Experiment direction](../experiments/direction.md)
