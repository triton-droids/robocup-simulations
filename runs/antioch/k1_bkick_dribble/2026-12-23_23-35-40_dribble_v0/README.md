# Dribble training artifacts

First training of the dribble rewards: `Booster-K1-BKick-Dribble`, continued from
Gustavo's `rolling_v1/model_2999.pt` (`K1_BKICK_INIT`). Size 4 ball, 4096
environments, 3000 iterations, default settings of the task.
See [provenance](provenance.json), the [compressed full log](train_dribble_v0.log.gz),
[saved configuration](params/agent.yaml) and the [evaluation records](evaluation).

The task saves every 100 iterations, so the stages are `model_1000.pt`, `model_2000.pt`
and `model_2999.pt`; there is no `model_999.pt` or `model_1999.pt`.

Evaluation: `check_bkick --dribble` and `--receive`, 64 environments, 1500 steps, seeds
0 and 1, for the three checkpoints and for the starting policy (`rolling_v1` in the file
names). Raw scores are preserved. These are simulation results on a flat, hard floor; no
default policy replacement or hardware deployment. B-Human attribution remains in the
repository policy provenance.
