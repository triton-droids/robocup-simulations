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
  Booster-K1-Kick-Blind-Critic  blind kick from scratch, step 1: warm the
                               critic (every kick blind, robot and ball
                               randomized, swing15 clip; K1_BALL_SIZE=3)
  Booster-K1-Kick-Blind          step 2: train the kick part from zero on
                               the clip tracking rewards (K1_KICK_CRITIC)
  Booster-K1-Kick-Blind-Aim      step 3: shooting rewards ramped in, aim
                               +-15 deg, from step 2 (K1_KICK_INIT)
  Booster-K1-Kick-Blind-Stance-Critic  stop into the default stance, step 1:
                               re-warm the blind kick's critic on the
                               stop-stance rewards (stop_stance.py), level 2
                               robot randomization (dr2.py)
  Booster-K1-Kick-Blind-Stance   step 2: the whole actor trains, the walk
                               anchored to k1_walk.pt (kick_train.py); from
                               policies/k1_Kick_Blind_Aim_Sim2real.pt
  Booster-K1-Chase-Clone         walk to the ball and kick it, seeing it all
                               the way (chase.py), step 1: copy the steered
                               blind-stance policy from the ball inputs
  Booster-K1-Chase               step 2: PPO, paid for the shot, less the
                               time used (K1_CHASE_INIT)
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
  Booster-K1-BKick-Dribble     Receive, and most requests are a dribble: keep
                               the ball rolling in a direction at a speed;
                               start it from a run of ours (K1_BKICK_INIT)
  Booster-K1-BKick-From-Walk   the same, first stage of their training, from
                               their walk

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
  stop_stance.py   walk rewards for stopping into the default stance
  dr2.py           robot randomization level 2 (wider, sustained pushes)
  kick_train.py    PPO for the gated kick: critic warm-up, kick training
  kick_curriculum.py  walking speed before a kick opens up as kicks succeed
  chase.py         walking to the ball: ball placement, the robot's belief of
                   it (K1 vision), the steering rule, rewards, levels
  chase_train.py   its PPO: cloning the steered policy, then fading it out
  ball.py          the ball: entity, contact sensor, where each episode puts it
  gated.py         MLP whose first layer gates the kick inputs (hard zero)
  gating.py        wraps a reward/termination term to count in one mode only
  rl_cfg.py        network sizes and PPO settings
  bkick.py         B-Human's kick environment: ball and kick state, their
                   observations, actions and rewards
  bkick_cfg.py     its robot, scene, randomization and PPO settings
  bkick_train.py   PPO starting from B-Human's checkpoints, their entropy band
  scripts/         train.py (mjlab's, with these tasks), checks of trained
                   runs (check_walk, check_critic, check_kick, kick_table),
                   reward_audit.py (walk reward calibration), teleop.py

The policy contract (joint order, gains, scales) is in ../k1_contract.py.
"""

import math

from mjlab.tasks.registry import register_mjlab_task

from k1_mjlab.bkick_cfg import make_bkick_env_cfg, make_bkick_rl_cfg
from k1_mjlab.chase import LEVELS
from k1_mjlab.chase_train import chase_iteration
from k1_mjlab.dr2 import PUSH_RAMP_ITERATIONS
from k1_mjlab.env_cfg import make_k1_chase_env_cfg, make_k1_kick_env_cfg, make_k1_walk_env_cfg
from k1_mjlab.kick import clip_path, policy_clip
from k1_mjlab.kick_curriculum import SPEED_LEVELS
from k1_mjlab.kick_train import aim_start_checkpoint, match_start_checkpoint
from k1_mjlab.rl_cfg import (
    AIM_RAMP_ITERATIONS,
    make_k1_chase_clone_rl_cfg,
    make_k1_chase_rl_cfg,
    make_k1_critic_rl_cfg,
    make_k1_kick_aim_rl_cfg,
    make_k1_kick_blind_aim_rl_cfg,
    make_k1_kick_blind_critic_rl_cfg,
    make_k1_kick_blind_rl_cfg,
    make_k1_kick_blind_stance_critic_rl_cfg,
    make_k1_kick_blind_stance_rl_cfg,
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



# Blind kick from scratch: only the walk (k1_walk.pt) is reused, the kick part
# is trained from zero, every kick is blind (the actor is told the ball lies at
# the clip's nominal spot; the real one is placed +-10 cm off and the critic
# sees it), robot and ball randomized as for the match kick, on the swing15
# clip. Three steps as the first kick and the aimed kick: warm the critic,
# track the clip, then the shooting rewards ramped in with aim +-15 deg.
# Train with K1_BALL_SIZE=3 (checked when training starts).
BLIND_CLIP = str(clip_path("kick_R_p000_t01_swing15"))
BLIND_ENV = dict(**KICK_TRAIN_ENV, clip_file=BLIND_CLIP, ball_dr=True, robot_dr=True, blind_probability=1.0)
BLIND_PLAY_ENV = dict(play=True, kick_probability=1.0, clip_file=BLIND_CLIP, blind_probability=1.0)
register_mjlab_task(
    task_id="Booster-K1-Kick-Blind-Critic",
    env_cfg=make_k1_kick_env_cfg(**BLIND_ENV),
    play_env_cfg=make_k1_kick_env_cfg(**BLIND_PLAY_ENV),
    rl_cfg=make_k1_kick_blind_critic_rl_cfg(),
)
register_mjlab_task(
    task_id="Booster-K1-Kick-Blind",
    env_cfg=make_k1_kick_env_cfg(**BLIND_ENV),
    play_env_cfg=make_k1_kick_env_cfg(**BLIND_PLAY_ENV),
    rl_cfg=make_k1_kick_blind_rl_cfg(),
)
_blind_aim_rl = make_k1_kick_blind_aim_rl_cfg()
register_mjlab_task(
    task_id="Booster-K1-Kick-Blind-Aim",
    env_cfg=make_k1_kick_env_cfg(
        **BLIND_ENV, shooting_ramp_steps=AIM_RAMP_ITERATIONS * _blind_aim_rl.num_steps_per_env,
    ),
    play_env_cfg=make_k1_kick_env_cfg(**BLIND_PLAY_ENV, shooting_ramp_steps=0),
    rl_cfg=_blind_aim_rl,
)

# Stop into the default stance (stop_stance.py): the walk learns to step back
# into the default stance whenever it stops, so a kick needs no stance gate and
# ends ready for the next one. Walk, stop, kick episodes: walk 1-4 s at the
# walk's random commands, stop 0.2-2 s (some kicks start before the feet have
# settled), kick blind with the shooting terms at full weight, then stand
# 2.5 s with the command held at 0 (the stop-stance rewards bring the feet
# back). Level 2 robot randomization (dr2.py), its sustained pushes ramped in
# over the first dr2.PUSH_RAMP_ITERATIONS of step 2. K1_BALL_SIZE=3.
_blind_stance_rl = make_k1_kick_blind_stance_rl_cfg()
BLIND_STANCE_ENV = dict(
    kick_probability=1.0,
    handoff_window_s=2.5,
    walk_before_kick_s=(1.0, 4.0),
    stop_before_kick_s=(0.2, 2.0),
    clip_file=BLIND_CLIP,
    ball_dr=True,
    robot_dr=True,
    robot_dr_level=2,
    blind_probability=1.0,
    shooting_ramp_steps=0,
    stop_stance=True,
)
BLIND_STANCE_PLAY_ENV = dict(
    play=True,
    kick_probability=1.0,
    walk_before_kick_s=(1.0, 4.0),
    stop_before_kick_s=(0.2, 2.0),
    clip_file=BLIND_CLIP,
    blind_probability=1.0,
    shooting_ramp_steps=0,
    stop_stance=True,
)
register_mjlab_task(
    task_id="Booster-K1-Kick-Blind-Stance-Critic",
    env_cfg=make_k1_kick_env_cfg(**BLIND_STANCE_ENV),
    play_env_cfg=make_k1_kick_env_cfg(**BLIND_STANCE_PLAY_ENV),
    rl_cfg=make_k1_kick_blind_stance_critic_rl_cfg(),
)
register_mjlab_task(
    task_id="Booster-K1-Kick-Blind-Stance",
    env_cfg=make_k1_kick_env_cfg(
        **BLIND_STANCE_ENV,
        push_ramp_steps=PUSH_RAMP_ITERATIONS * _blind_stance_rl.num_steps_per_env,
    ),
    play_env_cfg=make_k1_kick_env_cfg(**BLIND_STANCE_PLAY_ENV),
    rl_cfg=_blind_stance_rl,
)

# Walk to the ball and kick it, the ball in view all the way (chase.py), from
# the blind-stance policy: first clone it with its steering rule, then PPO.
# K1_BALL_SIZE=3; the second task needs $K1_CHASE_INIT, the first one's checkpoint.
_chase_rl = make_k1_chase_rl_cfg()
CHASE_ENV = {k: v for k, v in BLIND_STANCE_ENV.items() if k != "stop_stance"}
CHASE_PLAY_ENV = {k: v for k, v in BLIND_STANCE_PLAY_ENV.items() if k not in ("stop_stance", "play")}
register_mjlab_task(
    task_id="Booster-K1-Chase-Clone",
    env_cfg=make_k1_chase_env_cfg(**CHASE_ENV, raise_level=False),
    play_env_cfg=make_k1_chase_env_cfg(play=True, **CHASE_PLAY_ENV, play_probability=1.0, raise_level=False),
    rl_cfg=make_k1_chase_clone_rl_cfg(),
)
register_mjlab_task(
    task_id="Booster-K1-Chase",
    env_cfg=make_k1_chase_env_cfg(
        **CHASE_ENV,
        push_ramp_steps=max(0, PUSH_RAMP_ITERATIONS - chase_iteration()) * _chase_rl.num_steps_per_env,
    ),
    play_env_cfg=make_k1_chase_env_cfg(play=True, **CHASE_PLAY_ENV, play_probability=1.0,
                                       start_level=len(LEVELS) - 1, raise_level=False),
    rl_cfg=_chase_rl,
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
