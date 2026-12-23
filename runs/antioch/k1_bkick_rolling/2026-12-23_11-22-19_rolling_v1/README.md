# Rolling kick training artifacts

Continued training from Plus using Booster-K1-BKick-Rolling.
See [provenance](provenance.json), the [compressed full log](train_rolling_v1.log.gz),
[saved configuration](params/agent.yaml), and [evaluation records](evaluation/index.json).
Checkpoints model_999.pt, model_1999.pt and model_2999.pt preserve the requested stages.
The execution wrapper adds intermediate saves without altering PPO settings.

Evaluation uses size 4, 64 environments, 1500 steps and seeds 0/1. Rolling
conditions compare Plus and all three checkpoints; Plus conditions compare the
starting policy with the final checkpoint. Raw scores and failures are preserved.
These are simulation results; no default policy replacement or hardware deployment.
B-Human attribution remains in the repository policy provenance.
