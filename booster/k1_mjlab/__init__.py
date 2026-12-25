"""Booster K1 in mjlab. Importing this package registers its tasks.

  Booster-K1-Walk-Critic     train a critic for Booster's frozen k1_walk.pt
  Booster-K1-Kick-Critic     gated kick, step 1: warm the critic, actor frozen
  Booster-K1-Kick            gated kick, step 2: train the kick parameters
  Booster-K1-Kick-Walk-Critic  walk, stop, kick: re-warm kick_v1's critic
  Booster-K1-Kick-Walk         walk, stop, kick: train the kick from kick_v1,
                               speed curriculum, ball randomization
  Booster-K1-Kick-Aim          aim (paper Stage 3): shooting rewards, from a
                               Stage 2 kick (default policies/k1_kick.pt)
  Booster-K1-Kick-Match        the aimed kick for matches: robot randomization,
                               half the kicks blind, aim +-30 deg, from
                               policies/k1_kick_aim.pt; run
                               with K1_BALL_SIZE=3 (the league's ball)
  Booster-K1-BKick             B-Human's kick training environment (bkick.py):
                               walk to the ball and kick it where and as fast
                               as asked; trains on from their trained kick
  Booster-K1-BKick-Plus        the same on our robot: measured joint friction,
                               our perception (20-30 Hz, 0-100 ms late),
                               rolling balls from any side
  Booster-K1-BKick-Rolling     Plus, and a third of the balls roll in toward
                               the robot (kicks of a moving ball)
  Booster-K1-BKick-Receive     Rolling, and a moving ball may be stopped with a
                               first touch before it is kicked
  Booster-K1-BKick-Chain       Dribble, then a kick of the same ball at the same
                               target, from where the walk hands over (chain.py)
  Booster-K1-BKick-Dribble     Receive, and most requests are a dribble: keep
                               the ball rolling in a direction at a speed;
                               start it from a run of ours (K1_BKICK_INIT)
  Booster-K1-BKick-From-Walk   the same, first stage of their training, from
                               their walk
  Booster-K1-BWalk             B-Human's walk training environment (bwalk.py):
                               follow a velocity command, stand on zero; trains
                               on from their trained walk
  Booster-K1-BWalk-Plus        the same with our measured joint friction
  Booster-K1-BWalk-Rough       Plus on rough ground, as in their training
                               (rough.py)

Files
  robot.py         the K1 entity: Booster's XML, PD gains and default pose
  mdp.py           Booster's observation frame and action as mjlab terms
  env_cfg.py       the velocity-tracking environment (commands, rewards, ...)
  critic_only.py   PPO that loads Booster's actor, freezes it, trains the
                   critic; load_critic (critic_v1 and later critics)
  kick.py          task mode (loco/kick), the kick clip it plays, the kick
                   observations it gates
  kick_clip.py     the kick clips (booster/motions/*.pt): format, the tracked
                   bodies, one clip in the robot's order, where its ball goes
  kick_rewards.py  kick tracking rewards and terminations (paper Stage 2)
  kick_train.py    PPO for the gated kick: critic warm-up, kick training
  kick_curriculum.py  walking speed before a kick opens up as kicks succeed
  ball.py          the ball: entity, contact sensor, where each episode puts it
  gated.py         MLP whose first layer gates the kick inputs (hard zero)
  gating.py        wraps a reward/termination term to count in one mode only
  rl_cfg.py        network sizes and PPO settings
  bkick.py         B-Human's kick environment: ball and kick state, their
                   observations, actions and rewards
  bkick_cfg.py     its robot, scene, randomization and PPO settings
  bkick_train.py   PPO starting from B-Human's checkpoints, their entropy band
  bwalk.py         B-Human's walk environment: commands, pushes, their
                   observations (10-step history), rewards, the mirror
  bwalk_cfg.py     its robot, scene, randomization and PPO settings
  bwalk_train.py   PPO starting from B-Human's walk, with their symmetry
  scripts/         train.py (mjlab's, with these tasks), checks of trained
                   runs (check_walk, check_critic, check_kick, kick_table,
                   check_bkick, check_bwalk),
                   reward_audit.py (walk reward calibration), teleop.py

The policy contract (joint order, gains, scales) is in ../k1_contract.py.
"""

import math

from mjlab.tasks.registry import register_mjlab_task

from k1_mjlab.bkick_cfg import make_bkick_env_cfg, make_bkick_rl_cfg
from k1_mjlab.bwalk_cfg import make_bwalk_env_cfg, make_bwalk_rl_cfg
from k1_mjlab.chain import make_chain_env_cfg
from k1_mjlab.env_cfg import make_k1_kick_env_cfg, make_k1_walk_env_cfg
from k1_mjlab.kick import policy_clip
from k1_mjlab.kick_curriculum import SPEED_LEVELS
from k1_mjlab.kick_train import aim_start_checkpoint, match_start_checkpoint
from k1_mjlab.rl_cfg import (
    AIM_RAMP_ITERATIONS,
    make_k1_critic_rl_cfg,
    make_k1_kick_aim_rl_cfg,
    make_k1_kick_critic_rl_cfg,
    make_k1_kick_match_rl_cfg,
    make_k1_kick_train_rl_cfg,
    make_k1_kick_walk_critic_rl_cfg,
    make_k1_kick_walk_train_rl_cfg,
)

register_mjlab_task(
    task_id="Booster-K1-Walk-Critic",
    env_cfg=make_k1_walk_env_cfg(),
    play_env_cfg=make_k1_walk_env_cfg(play=True),
    rl_cfg=make_k1_critic_rl_cfg(),
)


# Gated kick (arXiv 2609.38852, Stage 2: tracking). Every episode is a kick:
# the walk is frozen, so walk-only episodes would teach nothing; each kick
# hands off to the walk at the clip's end and runs 1 s more, so the kick is
# judged on leaving the robot able to walk.
KICK_TRAIN_ENV = dict(kick_probability=1.0, handoff_window_s=1.0)

register_mjlab_task(
    task_id="Booster-K1-Kick-Critic",
    env_cfg=make_k1_kick_env_cfg(**KICK_TRAIN_ENV),
    play_env_cfg=make_k1_kick_env_cfg(play=True, kick_probability=1.0),
    rl_cfg=make_k1_kick_critic_rl_cfg(),
)

register_mjlab_task(
    task_id="Booster-K1-Kick",
    env_cfg=make_k1_kick_env_cfg(**KICK_TRAIN_ENV),
    play_env_cfg=make_k1_kick_env_cfg(play=True, kick_probability=1.0),
    rl_cfg=make_k1_kick_train_rl_cfg(),
)


# Walk, stop, kick: each episode walks 1-4 s at one velocity command (vx, vy,
# wz), stops (command 0) for 0-1 s, then kicks where it stands; 1 s of walk
# after the clip as above. The command's distribution goes from slow and
# straight to fast and turning as the kicks succeed, with 30% of commands
# from earlier levels (kick_curriculum.py). No ball: the kick's motion alone,
# the kick observations see a virtual ball where the real one would be (the
# ball and the aim come later). Play: the last level, no curriculum.
KICK_WALK_ENV = dict(
    kick_probability=1.0,
    handoff_window_s=1.0,
    walk_before_kick_s=(1.0, 4.0),
    stop_before_kick_s=(0.0, 1.0),
    speed_curriculum=True,
    physical_ball=False,
)
KICK_WALK_PLAY_ENV = dict(
    play=True,
    kick_probability=1.0,
    walk_before_kick_s=(1.0, 4.0),
    walk_speed_level=len(SPEED_LEVELS) - 1,
    physical_ball=False,
)

register_mjlab_task(
    task_id="Booster-K1-Kick-Walk-Critic",
    env_cfg=make_k1_kick_env_cfg(**KICK_WALK_ENV),
    play_env_cfg=make_k1_kick_env_cfg(**KICK_WALK_PLAY_ENV),
    rl_cfg=make_k1_kick_walk_critic_rl_cfg(),
)

register_mjlab_task(
    task_id="Booster-K1-Kick-Walk",
    env_cfg=make_k1_kick_env_cfg(**KICK_WALK_ENV),
    play_env_cfg=make_k1_kick_env_cfg(**KICK_WALK_PLAY_ENV),
    rl_cfg=make_k1_kick_walk_train_rl_cfg(),
)


# Aim (paper Stage 3): the kick from standing as Booster-K1-Kick, plus the
# shooting rewards, their weights ramped from 0 over AIM_RAMP_ITERATIONS, on
# the clip of the policy it starts from (kick_train.aim_start_checkpoint).
_aim_rl = make_k1_kick_aim_rl_cfg()
_aim_clip = str(policy_clip(aim_start_checkpoint()))
register_mjlab_task(
    task_id="Booster-K1-Kick-Aim",
    env_cfg=make_k1_kick_env_cfg(
        **KICK_TRAIN_ENV,
        shooting_ramp_steps=AIM_RAMP_ITERATIONS * _aim_rl.num_steps_per_env,
        clip_file=_aim_clip,
    ),
    play_env_cfg=make_k1_kick_env_cfg(play=True, kick_probability=1.0, shooting_ramp_steps=0,
                                      clip_file=_aim_clip),
    rl_cfg=_aim_rl,
)


# Match kick: Aim from the aimed kick, with the robot randomized for
# sim-to-real (env_cfg.add_robot_dr), half the kicks blind, the ball randomized, aim +-30 deg and
# the shooting terms at full weight from the start (the start policy already
# aims). The ball size comes from $K1_BALL_SIZE (ball.py); train with 3.
MATCH_AIM_RANGE = math.radians(30.0)
# Half the kicks blind (kick.TaskModeCommandCfg.blind_probability): the robot
# has no ball perception yet, and the kick must work both with and without it.
MATCH_BLIND_PROBABILITY = 0.5
_match_clip = str(policy_clip(match_start_checkpoint()))
register_mjlab_task(
    task_id="Booster-K1-Kick-Match",
    env_cfg=make_k1_kick_env_cfg(
        **KICK_TRAIN_ENV,
        shooting_ramp_steps=0,
        clip_file=_match_clip,
        ball_dr=True,
        robot_dr=True,
        aim_range=MATCH_AIM_RANGE,
        blind_probability=MATCH_BLIND_PROBABILITY,
    ),
    play_env_cfg=make_k1_kick_env_cfg(play=True, kick_probability=1.0, shooting_ramp_steps=0,
                                      clip_file=_match_clip, aim_range=MATCH_AIM_RANGE),
    rl_cfg=make_k1_kick_match_rl_cfg(),
)


# B-Human's kick training environment (bkick.py, docs/bhuman-kick-spec.md).
# BKick: the last stage of their staged training, from their trained kick, to
# train it on with our robot model. From-Walk: their first stage, from their
# walk; the stages in between are not automated.
register_mjlab_task(
    task_id="Booster-K1-BKick",
    env_cfg=make_bkick_env_cfg(),
    play_env_cfg=make_bkick_env_cfg(play=True),
    rl_cfg=make_bkick_rl_cfg("kick"),
)
register_mjlab_task(
    task_id="Booster-K1-BKick-From-Walk",
    env_cfg=make_bkick_env_cfg(final=False),
    play_env_cfg=make_bkick_env_cfg(play=True, final=False),
    rl_cfg=make_bkick_rl_cfg("walk"),
)

# Their kick trained on with our robot and perception (bkick_cfg.py, "plus").
register_mjlab_task(
    task_id="Booster-K1-BKick-Plus",
    env_cfg=make_bkick_env_cfg(plus=True),
    play_env_cfg=make_bkick_env_cfg(play=True, plus=True),
    rl_cfg=make_bkick_rl_cfg("kick", experiment="k1_bkick_plus"),
)

# Plus, with balls that roll in and are kicked while moving.
register_mjlab_task(
    task_id="Booster-K1-BKick-Rolling",
    env_cfg=make_bkick_env_cfg(rolling=True),
    play_env_cfg=make_bkick_env_cfg(play=True, rolling=True),
    rl_cfg=make_bkick_rl_cfg("kick", experiment="k1_bkick_rolling"),
)

# Rolling, where a touch that only stops a moving ball is not the kick.
register_mjlab_task(
    task_id="Booster-K1-BKick-Receive",
    env_cfg=make_bkick_env_cfg(receive=True),
    play_env_cfg=make_bkick_env_cfg(play=True, receive=True),
    rl_cfg=make_bkick_rl_cfg("kick", experiment="k1_bkick_receive"),
)

# Receive, with dribble requests next to the kicks: one policy for both.
register_mjlab_task(
    task_id="Booster-K1-BKick-Dribble",
    env_cfg=make_bkick_env_cfg(dribble=True),
    play_env_cfg=make_bkick_env_cfg(play=True, dribble=True),
    rl_cfg=make_bkick_rl_cfg("kick", experiment="k1_bkick_dribble"),
)

# Dribble, then kick the same ball at the same target, from states where
# Booster's walk hands over (chain.py, skill_chain.py).
register_mjlab_task(
    task_id="Booster-K1-BKick-Chain",
    env_cfg=make_chain_env_cfg(),
    play_env_cfg=make_chain_env_cfg(play=True),
    rl_cfg=make_bkick_rl_cfg("kick", experiment="k1_bkick_chain"),
)


# B-Human's walk training environment (bwalk.py), from their trained walk, to
# train it on with our robot model. Plus: our measured joint friction.
register_mjlab_task(
    task_id="Booster-K1-BWalk",
    env_cfg=make_bwalk_env_cfg(),
    play_env_cfg=make_bwalk_env_cfg(play=True),
    rl_cfg=make_bwalk_rl_cfg(),
)
register_mjlab_task(
    task_id="Booster-K1-BWalk-Plus",
    env_cfg=make_bwalk_env_cfg(plus=True),
    play_env_cfg=make_bwalk_env_cfg(play=True, plus=True),
    rl_cfg=make_bwalk_rl_cfg(experiment="k1_bwalk_plus"),
)
register_mjlab_task(
    task_id="Booster-K1-BWalk-Rough",
    env_cfg=make_bwalk_env_cfg(plus=True, rough=True),
    play_env_cfg=make_bwalk_env_cfg(play=True, plus=True, rough=True),
    rl_cfg=make_bwalk_rl_cfg(experiment="k1_bwalk_rough"),
)
