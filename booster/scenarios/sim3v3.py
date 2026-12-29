"""Antioch scenario: scripted K1 soccer (booster/sim3v3), draft prototype.

    antioch scenario run sim3v3 --set per_team=3 --set duration=60
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import antioch

PROJECT = Path(__file__).resolve().parents[2]


@antioch.scenario(config=None, tags=["k1", "robocup", "3v3", "eval"])
def sim3v3(
    run: antioch.ScenarioRun,
    per_team: int = antioch.param(3, description="Robots per team (1=1v1 chasers, 3=3v3)", ge=1, le=3),
    duration: float = antioch.param(60.0, description="Simulated seconds", ge=1.0),
    strategy_a: str = antioch.param("aggressive", description="Team A strategy"),
    strategy_b: str = antioch.param("defensive", description="Team B strategy"),
    kick_checkpoint: str = antioch.param("booster/policies/k1_kick_aim.pt",
                                         description="Gated kick checkpoint"),
    seed: int = antioch.param(0),
    video: bool = antioch.param(True, description="Render sim3v3.mp4 artifact (viewable in console)"),
) -> None:
    """Scripted K1 soccer match with plug-in walk/kick policies."""
    out = Path(tempfile.mkdtemp(prefix="sim3v3_"))
    python = os.environ.get("MJLAB_PYTHON", "/opt/mjlab/.venv/bin/python")
    cmd = [python, "-u", "-m", "sim3v3.game",
           "--duration", str(duration), "--per-team", str(per_team),
           "--strategy-a", strategy_a, "--strategy-b", strategy_b,
           "--kick-checkpoint", kick_checkpoint, "--seed", str(seed),
           "--out", str(out)] + (["--video"] if video else [])
    env = dict(os.environ, PYTHONPATH=str(PROJECT / "booster"), MUJOCO_GL="egl")
    subprocess.run(cmd, cwd=PROJECT, env=env, check=True)
    result = json.loads((out / "sim3v3.json").read_text())
    trajectory = result.pop("trajectory", [])
    (out / "sim3v3.json").write_text(json.dumps(result, indent=2))
    try:  # log the match into the run's Rerun telemetry (console Telemetry tab)
        import rerun as rr

        rr.log("field", rr.Boxes3D(centers=[[0, 0, 0]],
                                   half_sizes=[[4.5, 3.0, 0.01]]), static=True)
        for frame in trajectory:
            rr.set_time("sim_time", duration=frame["t"])
            for name, pos in frame["robots"].items():
                color = [40, 90, 255] if name.startswith("t0") else [255, 70, 60]
                rr.log(f"robots/{name}", rr.Boxes3D(
                    centers=[pos], half_sizes=[[0.18, 0.18, 0.45]], colors=[color]))
            rr.log("ball", rr.Points3D([frame["ball"]], radii=[0.095],
                                       colors=[[255, 140, 0]]))
    except Exception as exc:  # telemetry is viewability, never fatal
        print(f"rerun telemetry logging unavailable: {exc}")
    # Cap events in the results payload (65534-byte budget; a NaN run
    # errored on 18k fall events 2026-12-28). Full events stay in the
    # sim3v3.json artifact.
    budgeted = dict(result)
    budgeted["events_total"] = len(result.get("events", []))
    budgeted["events"] = result.get("events", [])[:300]
    run.add_results(budgeted)
    run.add_artifact(out / "sim3v3.json")
    if video and (out / "sim3v3.mp4").exists():
        run.add_artifact(out / "sim3v3.mp4")
    if (out / "sim3v3.rrd").exists():
        run.add_artifact(out / "sim3v3.rrd")
