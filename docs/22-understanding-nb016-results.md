# Understanding NB-016: selective REVE fine-tuning did not clear its gate

## Result

NB-016 trained REVE's new retrieval head and only its final transformer block.
The other 21 of 22 pretrained blocks stayed frozen. The run reached validation
rank **0.5146240** at epoch 5, compared with **0.5130809** for the frozen REVE
reference. That is a real but small increase of **0.0015431**.

The experiment's predeclared rule required a rank strictly above **0.5160809**
(the frozen reference plus 0.003). It missed by **0.0014569**, so the correct
decision is **reject this recipe**. No test retrieval ran, which prevents the
public test gallery from becoming a REVE tuning signal.

## What this does and does not show

The selective fine-tuning setup itself worked: it trained 3,928,064 parameters,
used the intended separate learning rates for head and final block, and finished
five high-exposure epochs. It therefore does not support the theory that REVE
was merely loaded incorrectly. It also does not prove that REVE can never help
on EEG; it says this particular small final-block adaptation is not promising
enough to spend more public-split experiments on now.

The frozen high-exposure EEGNet series remains the active comparison baseline:
its three seeds averaged 11.5083% subject-aggregated Top-5 on the earlier,
shared-participant public gallery. That score is not a transfer claim. The next
step is NB-017, which measures EEGNet under a stricter participant-and-image
holdout protocol.

## Checkpoint lesson fixed for future launchers

NB-016 scheduled validation after epoch 3 and manually evaluated again after
epoch 5. Lightning saved checkpoints only for the scheduled epoch-3 validation,
so the epoch-5 weights that produced the gate metric were not retained. This
does not affect the rejection, because no checkpoint is promoted.

The launcher now saves an explicit full `final-validation.ckpt` after any manual
final validation. NB-017 also writes an explicit full `final-training.ckpt`
after fit. This is necessary because the installed Lightning callback can leave
`last.ckpt` at the best-validation epoch rather than the terminal epoch.
