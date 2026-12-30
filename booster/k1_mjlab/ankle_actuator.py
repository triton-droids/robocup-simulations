"""mjlab actuator for the K1's four ankle joints: PD, then the parallel linkage's limits.

The same PD law as mjlab's IdealPd (``kp * (target - q) + kd * (dq_target - dq) + tau``),
with each joint's own gains and its own per-joint torque cap (``force_limit``, randomisable
as for IdealPd), and then the torque the two drive motors of each ankle can give, at
``k1_ankle.MARGIN`` (80 %) of their 38.3 N·m: see ``booster/k1_ankle.py``. The serial
``<motor>`` forcerange is set high (``k1_ankle.SERIAL_FORCERANGE``) so that MuJoCo never
clips before this does.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from k1_ankle import MARGIN, SERIAL_FORCERANGE, SIDES, limit_ankle_torch
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg, pd_torque

ANKLE_JOINTS = tuple(f"{s}_ankle_{a}_joint" for s in SIDES for a in ("pitch", "roll"))


@dataclass(kw_only=True)
class AnkleLinkageActuatorCfg(IdealPdActuatorCfg):
    gains: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    """Per joint name: (kp, kd, per-joint torque cap)."""
    margin: float = MARGIN
    stiffness: float = 0.0  # unused: per-joint gains come from ``gains``
    damping: float = 0.0
    effort_limit: float = SERIAL_FORCERANGE  # the MJCF <motor> forcerange

    def __post_init__(self) -> None:
        super().__post_init__()
        if set(self.target_names_expr) != set(ANKLE_JOINTS):
            raise ValueError(f"the ankle actuator drives exactly {ANKLE_JOINTS}")
        if set(self.gains) != set(ANKLE_JOINTS):
            raise ValueError(f"gains needed for {ANKLE_JOINTS}")

    def build(self, entity, target_ids, target_names) -> AnkleLinkageActuator:
        return AnkleLinkageActuator(self, entity, target_ids, target_names)


class AnkleLinkageActuator(IdealPdActuator[AnkleLinkageActuatorCfg]):
    def initialize(self, mj_model, model, data, device: str) -> None:
        super().initialize(mj_model, model, data, device)
        names = list(self._target_names)
        g = torch.tensor([self.cfg.gains[n] for n in names], dtype=torch.float, device=device)
        self.stiffness[:] = g[:, 0]
        self.damping[:] = g[:, 1]
        self.force_limit[:] = g[:, 2]  # per-joint caps; the MJCF forcerange stays high
        self.default_stiffness = self.stiffness.clone()
        self.default_damping = self.damping.clone()
        self.default_force_limit = self.force_limit.clone()
        # The linkage's share of the motors' torque, per env (dr2.ankle_margin
        # redraws it; cfg.margin otherwise).
        self.margin = torch.full((data.nworld,), float(self.cfg.margin), device=device)
        self.pairs = [(names.index(f"{s}_ankle_pitch_joint"), names.index(f"{s}_ankle_roll_joint"), s)
                      for s in SIDES]

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        tau = pd_torque(self.stiffness, self.damping, cmd)
        tau = torch.clamp(tau, -self.force_limit, self.force_limit)
        out = tau.clone()
        for ip, ir, side in self.pairs:
            out[:, ip], out[:, ir] = limit_ankle_torch(
                tau[:, ip], tau[:, ir], cmd.pos[:, ip], cmd.pos[:, ir], side, self.margin)
        return out
