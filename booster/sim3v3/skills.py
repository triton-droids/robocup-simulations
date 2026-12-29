"""Drop-in skill interface for K1 soccer (draft).

Strategy code should call skills, never policies directly. Each skill is a
named, parameterized capability with a clear start/done contract, so the
caller can change (scripted state machine today, a behavior tree / JEV-style
executor / learned policy later) without touching the skills, and a skill's
implementation can change (sim policy today, ROS adapter on the real K1
later) without touching the caller.

Skills:
  walk_to(x, y, face_yaw, speed, forward_only) -> (vx, vy, wz) command
  kick(aim_rad) / pass_to(teammate_xy)         -> gated kick policy
  get_up()                                     -> not yet available for K1

Current implementations live in game.goto_command (walk_to, forward-only
ball approach) and policy_multi.RobotPolicy.request_kick (kick/pass, aim
clamped to the trained +/-15 degrees). Perception is privileged state for
now; ball detection + localization estimates slot in behind the same
ball_pos/ball_vel reads in game.Game.
"""
