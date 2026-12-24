"""PPO for the B-Human walk environment: starts from their published walk, or
from a run of ours ($K1_BWALK_INIT), with their left-right symmetry.

Their checkpoint (policies/bhuman/K1_walk.pth) holds actor 344-256-128-128-13
and critic 359-256-256-128-1, in the layout bkick_train.load_bhuman reads.

Symmetry (their utils/runner_history_symmetry.py): every sample is also
learned from mirrored left to right, and the actor is penalized (0.01 x mean
squared error) where its action for the mirrored input is not the mirror of
its action. Both are rsl_rl's symmetry extension with bwalk.mirror.

Entropy band: as for the kick (bkick_train.py), with the walk's values.
"""

from __future__ import annotations

from rsl_rl.algorithms import PPO

from k1_mjlab.bkick_train import POLICIES, BKickPPO
from k1_mjlab.bwalk import mirror

WALK_CHECKPOINT = POLICIES / "K1_walk.pth"
ENTROPY_BAND = (-11.0, -10.0)  # summed over the 13 actions (K1.yaml)
SYMMETRY_COEF = 0.01


class BWalkPPO(BKickPPO):
    """From $K1_BWALK_INIT (their checkpoint or a model_*.pt of ours);
    default their trained walk, K1_walk.pth."""

    checkpoint = WALK_CHECKPOINT
    entropy_band = ENTROPY_BAND
    init_variable = "K1_BWALK_INIT"
    tag = "bwalk"

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        cfg["algorithm"]["symmetry_cfg"] = {
            "data_augmentation_func": mirror, "use_data_augmentation": True,
            "use_mirror_loss": True, "mirror_loss_coeff": SYMMETRY_COEF}
        return PPO.construct_algorithm(obs, env, cfg, device)
