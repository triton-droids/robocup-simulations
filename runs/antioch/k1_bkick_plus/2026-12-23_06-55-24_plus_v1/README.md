# K1 B-Human Kick Plus training artifact

Final checkpoint from `Booster-K1-BKick-Plus`, run `plus_v1`. Source, input policy,
configuration and file hashes are recorded in [provenance.json](provenance.json).
The starting checkpoint and its attribution are documented in the repository's
[policy provenance](../../../../booster/policies/bhuman/UPSTREAM.txt).

Files: [model_2999.pt](model_2999.pt), [full training log (gzip)](train_plus_v1.log.gz),
[saved agent configuration](params/agent.yaml) and [environment configuration](params/env.yaml).
The log is losslessly compressed; `gzip -dc train_plus_v1.log.gz` reads it.
These files are explicitly tracked on this artifact branch despite the general `runs/` ignore rule.
Earlier checkpoints and the full archive remain in the original local run folder.

This is an unevaluated training checkpoint. It does not replace a default policy
and has not been deployed on hardware. Comparison with the starting B-Human policy
remains unrun. Training observations are in the commit message and full log.

From the repository root, using an existing compatible mjlab environment:

```bash
K1_BALL_SIZE=4 PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_bkick --plus \
  --checkpoint runs/antioch/k1_bkick_plus/2026-12-23_06-55-24_plus_v1/model_2999.pt
```

Run the same command without `--checkpoint` to score the original B-Human kick.
