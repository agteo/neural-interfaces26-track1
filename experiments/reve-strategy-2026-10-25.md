# REVE experiment direction — 2026-10-25

## Decision in plain language

REVE is a **pretrained EEG model**: before we use it, it has already learned
general EEG patterns from many public recordings. For our task, we add a small
new prediction layer that maps its EEG features to the target image embedding.

The first REVE experiment will keep the pretrained model *frozen*. Only that
small new layer learns from Alljoined. This is the lowest-risk way to ask
whether the features REVE already knows are useful for our image-retrieval
task. It is not yet a claim that REVE is better than EEGNet.

If the frozen version is promising, later choices are:

1. repeat the comparison on more seeds;
2. test low-rank adapters (LoRA), which make a small targeted change to REVE;
3. fine-tune all of REVE only if the earlier stages justify the additional
   compute and submission-engineering work.

## Why this ordering

We want to reject weak ideas cheaply and reserve longer runs for ideas with
evidence. Each new model idea therefore follows this ladder:

```text
machine/readiness smoke test
    -> short single-seed validation screen
    -> full single-seed confirmation
    -> seeds 34 and 35 plus held-out transfer evaluation
    -> submission-package rehearsal
```

The smoke test checks that the model, its weight download, its preprocessing,
and available CPU/GPU memory work together. It does **not** measure quality.
The screen uses validation data only, so it cannot accidentally tune against
the test result. A one-seed gain is still an `investigate` result, not a model
promotion.

## Current baseline and near-term sequence

- Continue `NB-009` unchanged. It is the full, high-exposure EEGNet seed-33
  confirmation and supplies the fairer baseline for later comparisons.
- `NB-010` is the next REVE step after NB-009: a two-epoch, five-batch frozen
  REVE readiness test with no test phase.
- If NB-010 completes safely, create a distinct frozen-REVE five-epoch
  validation gate. Use the same public dataset, split, seed 33, batch size,
  low-RAM worker setting (`num_workers=0`), and validation metric as its
  EEGNet comparator.
- Run a full single-seed confirmation only if the gate improves the
  predeclared validation comparison. Then repeat on seeds 34 and 35 before
  treating REVE as a preferred model.

## Other opportunities, ordered behind the baseline and REVE test

1. **Better split:** add joint participant and image holdout. This is the most
   direct way to assess the sealed challenge's transfer problem. The current
   public split shares participants across partitions, so it is useful for
   controlled iteration but cannot demonstrate unseen-participant transfer.
2. **EEGNet regularisation/augmentation:** for example channel dropout. Test
   one change at a time only after the high-exposure baseline is clear.
3. **Additional permitted public EEG pretraining:** potentially useful, but
   needs more compute and complete data/licence disclosure.
4. **Ensemble:** consider only if independently retained models make different
   errors and the complete submission remains within the inference budget.

## REVE and competition submission

The competition permits pretraining on public data whose original licences
permit competition use, but requires every external corpus and a compute
estimate to be declared. REVE's public pretraining provenance must therefore
be included in any final method description. Sealed data may never be used.

A NeuralBench result is not itself a submission. A later REVE candidate must
be packaged as weights plus a self-contained `submission.py` that rebuilds the
architecture and preprocessing using only the evaluation worker's installed
packages. Validate that package locally before spending sealed-submission
quota. The complete inference pass must fit the competition's one-A100,
80-minute limit.

## Practical local constraints

- Keep `num_workers=0` on this laptop: increasing workers caused a Windows
  `MemoryError` and was slower overall under limited CPU RAM.
- Do not alter a run already in progress to chase throughput. Make speed
  changes a separately measured experiment.
- The RTX 4060 Ti may be under-utilised when data preparation/validation is
  the bottleneck; faster matrix precision or persistent workers cannot fix a
  CPU-memory bottleneck. Measure end-to-end epoch time, not GPU percentage.

## Sources

- Competition rules: <https://neural-interfaces26.github.io/rules.html>
- REVE model and pretraining-overlap disclosure: <https://facebookresearch.github.io/neuroai/neuralbench/models/reve.html>
- Submission contract: <https://facebookresearch.github.io/neuroai/neuralbench/auto_examples/biosignal_challenge_2026/plot_submission_guide.html>
