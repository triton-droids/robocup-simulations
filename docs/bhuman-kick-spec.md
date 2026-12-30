# B-Human K1 kick training environment (IsaacGymRL `K1_Ball`): spec and mjlab port

Sources read: `envs/t1_ball.py` (all 2087 lines; `k1_ball.py` is an empty subclass), `envs/K1_Ball.yaml`,
`envs/readme.md` (the staged kick curriculum; the top-level README only names the tasks), `envs/base_task.py`,
`utils/{runner,runner_history_symmetry,utils,model,terrain}.py`, `resources/K1/*.urdf`,
`pre-trained/WalkAndKick/{WalkingEngine.cpp,walkingEngine_k1.cfg,*.pth}`.
Line numbers are `t1_ball.py:N` unless another file is named. "N(0,s)" is a Gaussian with std s. In their
`apply_randomization`, `gaussian range [mu, s]` means `mu + s*randn` (utils.py:9-12). `uniform_log [lo,hi]` is
`lo + (hi-lo)*U1/k` with `k = -ln(clip(U2, 0.0067, 0.37))`, so k is in [0.994, 5.0] (utils.py:17-25). In 63 % of
draws k = 0.994, so the result is nearly uniform with a tail toward lo. Percentiles p10/50/90: [0.5,20] gives
1.9/8.1/17.2; [0.4,1.5] gives 0.48/0.83/1.34; [0,7.5] gives 0.55/2.9/6.4.

Timing: sim dt 0.002 s, decimation 10, so the policy runs at 50 Hz (dt = 0.02 s). PhysX TGS, 4 position / 1 velocity
iterations, 4096 envs. Every reward scale is multiplied by dt (`_prepare_reward_function`, 508-526).

---------------------------------------------------------------------------------------------------
## 0. Robot model used in training

- URDFs: `K1_locomotion.urdf`, `Ball_K1_locomotion_feet_box_left_bias.urdf` and `..._right_bias.urdf`, assigned
  round-robin `i % 3` (166). All three have 12 revolute leg joints. Head and arms are fixed joints, collapsed into the
  trunk. The arms are fixed at shoulder-roll +-1.35 rad (about B-Human's 78 deg arm pose), elbows at 0, with no arm
  collision geometry.
  - Variant 0: STL mesh collision for the feet and for the shanks (shank mesh scaled 0.8 in z).
  - Variants 1 and 2: a foot box 0.180 x 0.07 x 0.016 at (0.026, 0, -0.030), so the sole is at -0.038. A shank cylinder
    (r 0.045, length 0.07) plus a box 0.08 x 0.07 x 0.13 at z -0.13. Plus a small 1 cm toe bump box (0.01 x 0.005 x 0.01)
    at (0.11, +0.015 for left_bias or -0.015 for right_bias, 0.002) on both feet. This randomizes the ball-contact
    geometry at the toe.
- Joint order (Isaac): L hip pitch, roll, yaw, knee, ankle pitch, ankle roll, then the same for R. URDF limits: hip
  pitch [-3.0, 2.21]; hip roll L [-0.38, 1.57], R [-1.57, 0.38]; hip yaw +-1.03; knee [0, 2.35]; ankle pitch
  [-0.87, 0.345]; ankle roll +-0.345. URDF efforts are 30/35/20/40/20/20. These are `torque_limits`, used only by the
  rewards.
- Default pose (`default_joint_angles`): hip pitch -0.2, knee 0.4, ankle pitch -0.25, everything else 0.
- PD gains: kp hip pitch/roll/yaw 80, knee 80, ankle pitch 50, ankle roll 60 ("Values for IsaacGym"; the real robot
  uses 25 for ankle roll, see `envs/readme.md` "Motor Parameters"). kd hips and knee 4, ankles 2. Armature: hip pitch
  0.0478, hip roll 0.0340, hip yaw 0.0283, knee 0.0956, ankle 0.0565 (69-85). PhysX joint damping and friction are 0
  (42-44).
- Ball (`_create_ball_asset` 244-271, 178-218): sphere, radius 0.095 + U[-0.01, 0.01] drawn once per env at creation,
  mass 0.290 + U[-0.01, 0.01]. `heavy_ball`: with probability p the mass is x100, also at creation (190-192). Linear
  damping 0.75, angular damping 0.5, maximum linear velocity 20. Restitution 0.1, friction 1, rolling friction 0.3,
  torsion friction 0.1, contact offset 0.02.
- Sole points: `feet_edge_pos` are the four sole corners (x +0.1185 / -0.0665, y +-0.035, z -0.038) in the foot link
  frame. `feet_sole_pos` is (0, 0, -0.038).

## 1. Episode flow

### Robot reset (`_reset_idx` 537-638, `_reset_root_states` 758-789, `_reset_dofs` 679-693)
- Joints: default + N(0, 0.05) each, velocity 0. `last_actions` is set to `[dof_pos, 0]`. This quirk puts absolute
  angles where actions belong (689).
- Root: env origin on an 80 x 20 m trimesh (`_get_env_origins` 303-319) + U[-1, 1] in xy. z = 0.60 + terrain height.
  Yaw U[0, 2pi). Linear velocity xy N(0, 0.05), z N(0, 0.05); angular velocity N(0, 0.1).
- Gains are redrawn on every reset (560-604). All joints: stiffness and damping x U[0.95, 1.05], applied twice (562-566
  are duplicated), so the product is about [0.90, 1.10]. Then the four ankle joints are reset to nominal and drawn
  again: stiffness x U[0.8, 1.2], damping x U[0.9, 1.1]. Then the hip rolls (indices 1, 7): x U[0.9, 1.1] for both.
- Calibration offsets `dof_pos_offset` (606-632), redrawn on every reset. Pitch joints (hip pitch, knee, ankle pitch;
  indices 0, 3, 4, 6, 9, 10) N(0, 0.02). Roll joints (1, 5, 7, 11) N(0, 0.01). Hip yaws (2, 8) N(0, 0.005). The offset is
  added to the PD target and subtracted from the joint observation.
- Actuation delay `delay_steps` = randint(0, 10) physics substeps, drawn per env on every reset and ball reset
  (636, 658). Ball-observation delay `delay_ball_pos` = randint(0, 3), drawn on every reset (637). Details in §2.
- The gait phase is not reset (`gait_process` stays as it was).

### Ball spawn (`_reset_ball_root_states` 695-756)
- The envs whose current ball x lies at or beyond half the field width (`>= env_width*0.5`, about half of all envs) get
  the "far" distance and a rolling ball (700-706).
- Distance d along the robot's x: still-ball envs uniform_log [0.4, 1.5]; moving-ball envs [0.6, 1.5]. y = 0. The point
  is rotated by a random integer degree in [-180, 180), then by the robot's full root quaternion (709-718). So the ball
  is at any bearing around the robot. Ball z = terrain + r + 0.01 + 0.01.
- Moving envs: world vx and vy each get uniform_log [0, 7.5]. Both are positive, a quirk (723). 5 % of the moving envs
  instead have their speed turned to point straight at the robot (726-732).
- `force_ball_close` = 0.1: 10 % of each group get velocity 0 and distance exactly 0.4 m (still group) or 0.6 m (moving
  group) (737-753).
- The ball-position history buffer (4 entries) is filled with the spawn position (756).

### Kick request (`_resample_input_flags` 915-931, `_resample_kick_ball` 846-913)
Drawn on every ball reset:
- `flag_is_strong_kick` with probability 0.5.
- `flag_is_inaccurate_kick` with probability 0.3. Forced to 0 by `disable_extra_deviation_flag: true`.
- `flag_allow_deviation` with probability 0.5. Forced to 1 for a heavy ball, and forced to 0 by
  `disable_deviation_flag: true` (the initial setting).
- Direction: `direction_angle` U[-1, 1], times pi, relative to the robot yaw at request time, `robot_direction_ref`
  (876-882). The full circle, so the robot must walk around the ball for backward kicks.
- Range: strong kicks 20 m. Other kicks uniform_log [0.5, 20] m (884-885). `ball_end_target` = ball + range * (cos, sin)
  of the global direction (887-892), a fixed world point.
- Target ball speed (B-Human BallPhysics, deceleration `ball_friction` 0.3 m/s^2): v* = sqrt(2 * 0.3 * range). That is
  0.55 to 3.46 m/s, median about 2.2 m/s for normal kicks and 3.46 m/s for strong ones (1570, 1870). Deployment sends
  `kickVelocityRange` clipped to [0.5, 3.4] m/s (walkingEngine_k1.cfg).
- Mid-approach re-request (`reset_ball_request` 1035-1043): each step, with probability `reset_ball_request` (1e-4,
  final 5e-3), if `ball_close_to_kick_pose < 1` and 0.25 < min sole distance < 0.5 and the ball is not yet kicked, the
  direction and range are drawn again without moving the ball. `request_changed` is set to 0.
- Each step (`_update_kick_tensors` §4, 1130-1138) the direction and range are recomputed from the current ball to the
  fixed target: `direction_angle_current` = bearing of ball-to-target in the current trunk-yaw frame, and `range` =
  |target - ball| clipped at 20. So a rolling ball keeps pointing at the same target point.

### Kick registration (1082-1098)
- `l_dis` and `r_dis`: minimum 2D distance from the ball centre to each foot's four sole corners
  (`_helper_ball_sole_distance` 1928-1949). The kicking sole is the nearer one.
- `allow_ball_kick` (1093) = [angle between the kicking sole's displacement and the sole-to-ball direction < 90 deg AND
  episode_len > 5 AND sole speed > 0.1 m/s AND that sole's lowest corner > 3 mm above the ground] OR episode_len > 50.
  Operator precedence makes the final OR apply to the whole bracket.
- Kicked when min distance < r + 0.01 + 0.04 (= 0.145 m) AND one of: [ball still for > 10 steps and its velocity
  changed by > 0.01 m/s in one step] or [velocity changed by > 0.1 m/s and `allow_ball_kick`] or [heavy ball].
- `ball_kicked_counter` then counts up every step. `ball_velocity_norm_at_kick` is the running maximum of the ball's 3D
  speed over counter >= 2 (1143). `ball_vel_before_kick` and `ball_pos_at_kick` are frozen at the kick.
- The kick's sole yaw ratio (1214-1220) is the minimum over the kick window.

### Ball reset without ending the episode (`_check_termination` 1423-1476; `_reset_ball_idx` 640-677)
- `ball_kicked_counter >= time_after_kick` (20 steps = 0.4 s; x3 for a heavy ball). Then, with probability 0.8, a new
  ball is spawned as above. With probability 0.2 (`keep_old_ball_when_reset`) the ball stays where it rolled and only a
  new request is drawn.
- Random reset, per step: probability `random_ball_reset[g]` with g = 0 (no deviation), 1 (deviation) or 2 (deviation
  and strong). Initial values 1e-4 for all three; final [0.01, 0.02, 0.02]. Only if fewer than 3 kicks so far and
  [(close < 1 and min distance < 0.1185 + 0.095) or the ball is being kicked].
- Distance reset: probability `random_ball_distance_reset` (5e-5, final 5e-4) while 0.3 < min distance < 0.5.
- A ball reset also resets: `episode_length_buf` to 0 (659), so the 30 s limit applies per ball; the flags; the
  counters; `cmd_resample_time`; the overshoot counter; the odometry-noise factors; the freeze flag.
- `ball_reset_counter` counts only resets of kicked balls (1470).

### Number of kicks and terminations (1423-1476)
- Kicks per episode: the episode ends as a time-out when `ball_reset_counter > episode_number_of_kicks` (3) at a
  kicked-ball reset, so on the 4th kicked ball.
- Terminations: root velocity `sum(v^2 + w^2)` > 400. Trunk height < 0.30 m: `terminate_counter` latches (once > 0 it
  keeps counting) and the episode ends after > 5 steps (0.1 s). Time-out: per-ball episode length > 1500 steps (30 s).
  `terminate_contacts_on` is empty.
- Pseudo-time-out without a reset (1474): `time_out_buf |= episode_length == cmd_resample_time`. `cmd_resample_time` is
  randint(2 s, 20 s) and is rescheduled in `_resample_commands` (933-945) only if the ball is more than 0.145 m from the
  soles. The runner cuts the GAE chain there and bootstraps (§5).
- Quirk: `extras["time_outs"]` is only refreshed when some env resets (638).
- Envs and balls that leave the field (+0.75 border) are teleported around (wrap-around), along with their buffers
  (`_teleport_robot` 791-844).

### Pre-kick ball handling (`_update_kick_tensors` 1140-1212)
- Slow-down (1145): while not kicked and speed > 1.5 m/s, the velocity is multiplied by 0.97 - 0.2 * max(d - 2, 0) each
  step, d = ball distance.
- `add_ball_vel` (1183-1193): probability 1e-5 (final 1e-4) per step, once per ball, while 0.35 < min distance < 0.55.
  Robot-frame vx = U[0, 0.5], vy = U[0, 1] - 1, so vy is always in [-1, 0]: a bug.
- `add_ball_vel_in_direction` (1195-1209): same gating, plus the ball must be ahead (x > 0) and translation ratio < 1.
  The ball gets a velocity along the kick direction + N(0, 0.5) rad, speed 0.5 * U[0.5, 1].

## 2. Observations

### Actor, 59 numbers (1550-1585)
| idx | content | scale | noise |
|---|---|---|---|
| 0-2 | projected gravity | 1 | + N(0, 0.01) |
| 3-5 | base angular velocity (body frame) | 1 | + N(0, 0.1) |
| 6-7 | ball xy relative to the **sole origin** (mean of both feet's `foot_pos + R_foot*(0,0,-0.038)`), rotated into the trunk-yaw frame (1103-1126) | 0.1 | ball noise below |
| 8 | kick direction / pi (`direction_angle_current` + direction noise) | | + N(0, 0.01) rad |
| 9-10 | cos and sin of 2 pi phi, times (freq > 0) | | |
| 11-22 | `q - offset - default` | 1 | + N(0, 0.01) |
| 23-34 | joint velocity: raw finite difference over the last 2 ms substep (`custom_dof_vel` 997), not `qvel` | 0.1 | + N(0, 0.5) before scaling |
| 35-47 | last actions, `clip(a, +-2)`, all 13 (the frequency included, so it is clipped at +-2, not +-0.5) | 1 | |
| 48 | strong flag | | |
| 49 | inaccurate flag (forced 0; deployment index 49 is the steal-kick over/undershoot flag, 0 for the inner kick) | | |
| 50 | allow-deviation flag (deployment: `justHitTheBall`/`forceFastKick`, "imprecise") | | |
| 51-52 | ball velocity xy in the trunk-yaw frame, true and not delayed | 0.1 | (v + N(0, 0.01)) x U[0, 2] per component, per step |
| 53 | 0 (velocity z slot) | | |
| 54-55 | sin and cos of the noisy direction | | |
| 56 | target speed sqrt(0.6 * range) | 0.1 | + N(0, 0.05) |
| 57-58 | previous step's ball xy (`last_relative_ball_pos`) | 0.1 | the same noise sample as 6-7 |

Ball-position noise (1522-1544, drawn fresh each step):
- Ball position before noise: `buffered_global_ball_pos[delay]`. The buffer holds 4 entries, newest last, so a delay of
  0, 1 or 2 means the position is 3, 2 or 1 policy steps old (60/40/20 ms; 1028-1029, 1124). With `ball_freeze_at_kick`
  (drawn with probability 0.2 on the first kick step, 1115-1120), the ball position is frozen at its global pre-kick
  value until the ball resets. The robot still moves, so the relative position changes.
- Distance-scaled Gaussian: sigma_x = 0.03 + 1.97 * clip((|x| - 0.5)/9.5, 0, 1). sigma_y = 0.03 + 0.32 *
  clip((|y| - 0.5)/9.5, 0, 1). Noise = N(0, 1) * sigma (`ball_pos_noise_scale_range` [0.5, 10], `ball_pos_noise_x`
  [0.03, 2.0], `_y` [0.03, 0.35]).
- Odometry drift (1506-1518, 1539-1540): `odo_noise_factor` (x, y) ~ N(0, 0.01), drawn per ball reset (signed). The
  noise is factor * (sum over the last 10 steps of |odometry translation| in x and y), plus 0.2 * factor_y * sum of
  |yaw change|, added to both x and y. Odometry translation is computed from the stance-foot displacement in the moving
  frame, like a step odometry.
- The same noise sample is added to the current and the previous ball, so their difference is noise-free.

### Privileged, 16 numbers (1587-1598)
- 0-3: base COM x, y, z and base-mass randomization. These are the raw U(0, 1) samples (`return_noise=True` returns the
  unit draw, 276-287).
- 4-6: base linear velocity + N(0, 0.05).
- 7: trunk height above the terrain + N(0, 0.02).
- 8-10: push force x 0.1.
- 11-13: push torque x 0.5.
- 14: `inside_kick_pose_counter`.
- 15: `ball_close_to_kick_pose`.
- The critic input is actor obs + privileged, 75 numbers (utils/model.py).

The deployment input order (WalkingEngine.cpp 922-1006) matches this table. Differences:
- Deployment feeds `rawFrequency` already clipped to +-0.5 at index 47.
- The old ball is the previous call's ball, reset to the current one if it jumped more than 0.2 m.
- The ball is clipped at 2 m and the velocity at 2 m/s.
- The robot frame confirms what `bhuman_k1.py` assumed: the midpoint of the sole origins (`feet_sole_pos`
  (0, 0, -0.038), not the box centre) and the trunk yaw.

## 3. Rewards (K1_Ball.yaml `rewards.scales`, times dt)

### Shared state (computed in `_update_kick_tensors`, 1147-1181)
- `bk` = ball in the kick-direction frame (ball position rotated by -`direction_angle_current`).
- `y_ratio` = clip((|bk_y| - 2*0.06) / (2*0.095), 0, 1).
- `trans_ratio` = clip((|atan2(bk_y, bk_x)| - 0.3) / 1.2, 0, 1).
- `dist_ratio` = clip((|ball| - `ball_distance_offset` (0.3, later 0.7)) / 0.4, 0, 1).
- `rot_ratio` = clip((|direction_angle_current| - `ball_rotation_offset` (0.1, later 0.2)) / 0.4, 0, 1).
- `ball_close_to_kick_pose` (C) moves toward -1 + 2 * max(those four ratios), rate-limited to +-0.04 per step. C = -1
  means fully in the kick pose; C < 1 means "close".
- `inside_kick_pose_counter` (K): += `kick_pose_increase_value` (0.025, later 0.2) per step while C < 1 or the ball is
  being kicked, capped at 1. It does not grow after the kick. It is set to 0 otherwise. At 0.025 it takes 0.8 s to fill.
- Kick pose = ball - 0.35 * clip(C, 0, 1) * u_kick (`kick_pose_x` [0, -0.35]), so it moves onto the ball as C goes to 0.
- `filtered_ball_pos`: a low-pass of bk with factor 0.9 when the max ratio is 1, else 0.2. Its sign of y picks the side
  of the walk target (left or right foot).

### Regularization
| term | w | formula |
|---|---|---|
| terminate | -100 | `terminate_counter > 0` (trunk was below 0.30 m) |
| base_height | -40 | (h - 0.50)^2 |
| orientation | -5 | sum g_xy^2, x2 once the ball is kicked |
| torques | -2e-4 | sum tau^2 (unclipped PD torque, averaged over the 10 substeps) |
| torque_tiredness | -1e-2 | sum min((tau / tau_URDF)^2, 1) |
| power | -2e-3 | sum max(tau * qd, 0) |
| lin_vel_z | -2 | (filtered base v_z)^2, an EMA with factor 0.1 in the body frame |
| ang_vel_xy | -0.2 | sum w_xy^2 |
| dof_vel | -1e-4 | sum qd^2 |
| dof_acc | -1e-7 | sum (dqd / dt)^2 |
| root_acc | -1e-4 | sum (d root vel_6 / dt)^2 |
| action_rate | -1 | sum over 13 of (a_t - a_{t-1})^2 (clipped actions) |
| dof_pos_limits | -1 | count of joints outside 95 % of their range |
| actions_in_range | -1 | sum over 12 of \|a_raw - clip(a_raw, +-2)\| |
| action_pos_limits | -1 | count of joints with default + a outside the joint limits |
| torque_limits | -0.01 | sum max(\|tau\| - tau_URDF, 0) |
| collision | -1 | count of bodies matching Trunk/H1/H2/AL/AR/Waist/Hip/Shank/Ankle with \|net contact force\| > 1 N. Ball contacts count, so shin or ankle kicks are penalized |
| feet_slip | -0.1 | sum over feet of \|dp_foot / dt\|^2 (3D) x contact, for episode_len > 1 |
| feet_yaw_diff | -0.25 | wrap(yaw_R - yaw_L)^2 |
| feet_yaw_mean | -0.25 | wrap(trunk yaw - mean foot yaw)^2 |
| feet_roll | -0.1 | sum roll^2 |
| feet_distance | -0.25 | clip(0.192 - lateral foot distance in the trunk-yaw frame, 0, 0.1) |
| ground_pressure | -0.1 | at touchdown (contact rising edge): max(0, -(v_z,filtered + 0.2)); filtered foot velocity uses 0.3/0.7 |
| feet_swing | +3 (later 0.75) | left foot in swing (\|phi - 0.25\| < 0.1) and not in contact and counter < 7.1, plus the same for the right foot at phi 0.75. The counter goes +1 when that holds, else -0.2, clamped at 0 (1740-1747) |
| feet_height | -0.25 | in the swing window: 1 - exp(-min(z_swing - z_stance - 0.02, 0)^2 / 0.0005), per foot |
| gait_phase_factor | -0.1 | (a13 - clip(a13, +-0.5))^2 |

Foot contact is kinematic: a foot is in contact when any sole corner is within 1 cm of the terrain height
(1408-1413). It is not force based.

### Ball terms
`D` = `_helper_ball_kick_direction` (1832-1861), computed once per step before the other rewards (1485-1486):
- n = `ball_kicked_counter`.
- Active while 0 < n <= 11: `clip_factor` zero once n - 1 > 10. Time weight `time_ratio` = 1 - clip((n - 1)/50, 0, 1).
- Angle error e = wrap(`direction_angle_current` - atan2(true ball velocity)).
- r = 2 exp(-e^2 / s) - 1, in [-1, 1]. s = `kick_direction_sigma_range` (1, final 0.05), or
  `kick_direction_sigma_just_hit` (1, final 0.5) when the inaccurate flag is set.
- If r < 0: r *= `kick_direction_negative_factor` (0.1, final 3) x (1 - 0.45 * min(v_before_kick, 2)) x
  (0.1 + 0.9 * clip((request_changed - 12.5)/25, 0, 1)).
- If r >= 0: r *= `height_ratio` clip((h - 0.45)/0.04, 0, 1) x K^2 x (0.5 + 0.5 * sole_yaw_ratio). With allow_deviation
  the last two factors are 1. With `disable_sole_yaw_direction_penalty` the sole-yaw factor is 1.

| term | w | formula |
|---|---|---|
| ball_kick_direction | 10 (later 5) | D |
| ball_kick_velocity | 4 | g = exp(-(v* - v_kick)^2 / sigma_v) x (n > 1), sigma_v = `ball_velocity_range_sigma_scale` (1, final 0.5). Result: D x 0.1 x v_kick if D < 0, else g x D. All kick types (1866-1875) |
| ball_kick_velocity_strong | 5 | v_kick x (D if D >= 0 else 0.1 D), strong flag only. Linear in speed, unbounded (1877-1881) |
| ball_walk_speed | 2 (later 1, then 0.75) | below |
| ball_walk_target_overshoot | -100 (later -10, then 0) | (o / 10) x (1 - clip((\|v_ball\| - 0.3)/0.7, 0, 1)) x (not kicked). o is set to 10 when the "obvious kick leg" (the sign of bk_y, held while \|bk_y\| > 5 cm or the sign is unchanged) drops to 0, i.e. the ball crosses the centre line, and episode_len > 25. Otherwise o decrements by 1 per step (1158-1161, 1951-1952) |
| ball_sole_yaw | 0 at first (commented out); stage 2 25, then 15, 5, 0 | K^2 (1 with deviation) x sole_yaw_ratio x (D > 0). sole_yaw_ratio = exp(-wrap(+-`target_sole_yaw_angle` - (yaw_kickfoot - kick direction))^2 / `target_sole_yaw_sigma`): + for the left foot, - for the right. Angle 0, later 1.5705 (an inside-foot kick); sigma 1, later 0.1 |

`ball_walk_speed` (1883-1926), with v = filtered (vx, vy) in the body frame and w = filtered w_z:
1. `allow_pos` = (D >= 0).
2. `vision` = 2 exp(-bearing_ball^2 / 0.75) - 1, with the ball bearing from the trunk.
3. `walk_dir` = 2 exp(-(angle(walk_target) - angle(v))^2 / 0.75) - 1, set to -1 if negative and then multiplied by
   4 x `negative_walk_speed_factor`.
   - Note: line 1896 `clip(min=1.0, max=0.0)` always gives 0, so `ball_vision_factor_scaling` is always 1. That makes the
     factor 4 constant and `max_rotation_positive_factor` 1.
4. If C < 1: `walk_dir` = max(`walk_dir`, -1). Else `walk_dir` *= `allow_pos`.
5. Turn term: \|w\| x [`allow_pos` if w * ball_y >= 0, else min(-clip(\|w\| - 0.3, 0, 1), min(vision, 0))]. Positive
   values are multiplied by 1 - clip((\|w\| - 4)/0.5, min 0).
6. `ratio` = 0 when C < 1 and the ball is within 0.6 m, else 1.
7. If `walk_dir` >= 0: \|vx\| and \|vy\| are capped at 0.5 m/s (`clip_max_speed_near_ball`) when `ratio` = 0, else at
   3 m/s. A positive turn term is capped at 0 when `ratio` = 0, else at 3.
8. Reward = \|(vx, vy)\| x `walk_dir` + turn term.

The walk target (`_helper_walk_target` 1777-1808):
- Start from the kick pose in the trunk frame. Add a perpendicular offset of +-(0.06 + clip((trans_ratio - 0.5)/0.5, 0)
  x (r + 0.1)); the side comes from the sign of the filtered ball y.
- Blend it toward an avoidance target with weight a = 0 if C < 1, else clip(-x/0.3, 0, 1), where x is the ball's
  coordinate along the kick direction, relative to the trunk. The avoidance target is the ball shifted by
  +-`ball_avoidance_range` (0.55 m) sideways and by -0.2 clip(\|y\|/0.3) + 0.3 clip(max(-x, 1 - \|y\|/0.3), 0, 1) along
  the kick direction. It walks the robot around the ball when it stands on the wrong side.

Not used (weight 0 or absent): `dof_vel_limits`, `torque_high`, `feet_slip_z_rot`, `feet_vel_z`, `ball_vision_cone`,
`waist*`, `ankle_not_allowed` (the ankle polygon, 2074; its target clipping is commented out at 972-978).

## 4. Action, gait, PD, domain randomization

- Action: 13 numbers (961-969). The first 12 are leg targets: target = clip(default + offset + clip(a, +-2), joint
  limits), with action_scale 1 (radians). The 13th is the step frequency: f = 1.5 + clip(a13, +-0.5) Hz. Note f is
  computed from the previous step's clipped action (`self.actions` is read at 964, before it is overwritten at 968).
- Phase: phi <- fmod(phi + 0.02 f, 1) after physics (1026). Left swing at phi 0.25, right at 0.75 (`swing_period` 0.2
  of the cycle). There is no reference trajectory: the phase only enters through the observation and the swing,
  height and phase rewards.
- PD per substep (982-999): tau = kp (target_delayed - q) - kd * qd_f. qd_f is an EMA of the finite-difference velocity
  (0.78 old / 0.22 new).
  - Then Coulomb friction: tau -= min(f_j, \|tau\|) sign(tau), with f_j ~ U[0, 2] N m per joint per env, drawn once at
    creation (89).
  - Then clip to `torque_clipping` [50, 50, 30, 60, 30, 30] (hip pitch, roll, yaw, knee, ankle pitch, ankle roll).
    Open question: whether PhysX also clamps to the URDF effort (30/35/20/40/20/20) in effort mode.
  - Delay: an env with `delay_steps` = k keeps the old target for the first k substeps of each policy step (983).
- Domain randomization, and when it is drawn:
  - At creation, once: base COM +-0.10 m on each axis (large), base mass x U[0.8, 1.2], other COMs +-5 mm, other masses
    x U[0.98, 1.02]; foot friction U[0.3, 1.5], compliance U[0.5, 1.5] and restitution U[0.1, 0.9] (296-301); joint
    friction; ball radius and mass; heavy ball; terrain patch friction.
  - Every reset: PD gains, calibration offsets, actuation delay, ball delay, initial-state noise.
  - Every ball reset: flags, direction and range, odometry-noise factors, ball freeze, actuation delay.
  - Every step: observation noise, random ball velocities, re-requests, random ball resets.
  - All envs at once (global step counter):
    - Velocity "kicks" every 3 s (1351-1357): v_xy += N(0, 0.3), v_z += N(0, 0.1), w += N(0, 0.1).
    - Force pushes every 5 s for 2 s (1359-1391): F_y ~ N(0, 5) N and torque ~ N(0, 2) N m on the trunk, in the local
      frame.
- Ground-friction fix (utils/terrain.py 95-147): IsaacGym ignores the shape friction against the trimesh, which "always
  uses the terrain friction". So the field is cut into 5 m patches, each with its own friction U[0.3, 1.0]. In
  practice, foot and ball friction come from the patch, and the foot and ball shape frictions above probably do
  nothing. The terrain is 8 strips of 10 x 20 m: 5 flat, 1-2 random uniform (+-3.75 cm), 1-2 discrete 2 cm obstacles.

## 5. PPO (utils/runner.py; the kick uses this `Runner`, not `Runner_History`)

- Network (utils/model.py): actor 59-256-128-128-13 ELU; critic 75-256-256-128-1 ELU; a state-independent `logstd`
  initialized at -2. No observation normalization.
- Rollout: 24 steps. Then 20 epochs, each on the **whole** batch (no minibatches). Each epoch recomputes the values and
  GAE with the current critic (131-144).
- gamma 0.98, lambda 0.95, clip 0.2. Value loss: plain MSE, coefficient 1, not clipped. Advantages normalized. Adam,
  gradient-norm clip 1.0.
- Time-outs: `rewards[time_out] = V(s)` (a replacement, not r + gamma V), and done = done | time_out (134-138).
- Bound loss: coefficient 1 on the action mean outside +-2 (151).
- Entropy (153-183): loss += -0.01 x H + 0.01 x (clamp(H, min, max) - H)^2, where H is the summed 13-dimension Gaussian
  entropy averaged over the batch. Above max the bonus and the quadratic balance at H = max + 0.5. Ranges: [-11, -10]
  (sigma about 0.11 per dimension), then [-15, -14] (about 0.079), then [-16.6, -16.5] (about 0.068). The published
  K1_kick_inner.pth has mean sigma 0.0715.
- Adaptive learning rate per epoch: KL > 2 x `desired_kl` divides it by 1.5; KL < `desired_kl` / 2 multiplies it by 1.5.
  Bounded to `learning_rate_range` [1e-4, 1e-2], later min 1e-5. Initial learning rate 1e-8, so it warms up in about 23
  epochs. `desired_kl` 0.01, later 0.003.
- Symmetry: commented out in `Runner` (157-182). Its mirror function does not match the kick's observation layout and
  needs a `learn_ball` key that the yaml does not have. `Runner_History` (walk, `--history`) uses mirrored data
  augmentation:
  - The batch is doubled with mirrored observations, privileged observations and actions; same rewards and dones;
    old log-probabilities copied from the originals.
  - Log-probabilities are clamped to [min(-20, ...), max(20, ...)].
  - Plus 0.01 x MSE(mu(o), mirror(mu(mirror(o)))) (runner_history_symmetry.py 104-190).
  - Mirror: swap the legs; negate roll, yaw and ankle roll (local indices 1, 2, 5); negate gravity y and angular
    velocity x and z; negate ball y and the direction sine; negate the gait cos/sin (a pi phase shift); keep the
    frequency; privileged: COM y, velocity y, force y, torque x and z (565-590). It requires `env.num_history`, which the
    kick env does not have.
- Starting point: `pre-trained/WalkAndKick/K1_walk_start_for_kick.pth` (59-input, a kick-environment walk) or
  `K1_kick_inner.pth` (trained). Both are {model: actor/critic/logstd, optimizer}, shapes as above, loaded with
  `strict=False`.

## 6. Port to mjlab: mechanism per piece, what to reuse, what is new

### Step order matters
mjlab's `ManagerBasedRlEnv.step` (manager_based_rl_env.py 386-500) runs: actions, then decimation, then terminations,
then rewards, then step/interval events, then resets, then `sim.forward()`, then `command_manager.compute`, then
observations. B-Human runs its ball state machine (`_update_kick_tensors`) before terminations and rewards.

Options:
- (a) Subclass the env and call `kick_state.pre_reward_update()` right after the decimation loop. This is exact.
- (b) Do that update in the first termination term (the termination manager runs first).
- (c) Accept a one-step lag by doing it in `CommandTerm._update_command`.
Use (a). Ball-only resets write the ball root state inside that update; derived quantities need a refresh after it
(see the docstring at 412-425).

### Map
| B-Human piece | mjlab mechanism | reuse / new |
|---|---|---|
| Robot: 12 actuated leg joints, arms fixed at shoulder roll -+1.35 | `EntityCfg` from our `robot.get_spec` (K1_22dof MJCF). Hold the arms and head with PD at B-Human's arm pose (their real robot uses kp 40, kd 1), or weld them | reuse `robot.py` spec editing (`FOOT_SITES`, `FOOT_GEOMS`, `foot_priority`). New: arm pose (`bhuman_k1.arm_pose`), and the joint ranges checked against the URDF limits |
| Toe bump and shank collision variants | add geoms in `get_spec`: shank box/cylinder for ball contact, a 1 cm toe bump; randomize the bump's y per episode (+-0.015, or parked inside the foot) with a geom-pos DR event | new |
| PD: filtered finite-difference D term, Coulomb friction on the command, clip [50, 50, 30, 60, 30, 30], per-episode 0-9 substep delay | custom actuator subclassing `IdealPdActuator`, as `ankle_actuator.AnkleLinkageActuator` does. mjlab delay: `delay_min_lag=0`, `delay_max_lag=9`. Check that the lag can be held per episode (`delay_hold_prob`, `delay_update_period`) | pattern from `ankle_actuator.py`. Decide whether to keep our ankle linkage limits (more realistic) or B-Human's clip (exact). Gains are B-Human's (80/80/80/80/50/60, or 25 real for ankle roll), not Booster's `k1_contract` |
| Action (13): leg targets plus frequency; phase phi | new `ActionTerm`, as `mdp.BoosterWalkAction` is built: default + offset + clip(a, +-2), clipped to limits. f from the previous a13. phi advanced in `process_action` | new; offsets come from the calibration event |
| Kick request, flags, direction, range, target, kick pose, C, K, kick counter, freeze, odometry buffer, ball buffer and delay, re-requests, random ball velocities, slow-down, ball-only resets | one `CommandTerm` ("bhuman_kick") holding all of §1-§3's state; its own per-ball step counter instead of `episode_length_buf`; `pre_reward_update()` as above | new (most of the work, about 600 lines). Ball writes: `ball.write_root_state_to_sim`, as `ball.place_ball` does |
| Ball entity, size 3 (r 0.095, 0.29-0.3 kg), DR radius and mass | `ball.py` `ball_cfg` with `K1_BALL_SIZE=3` gives (0.095, 0.3); `ball_dr` events (`dr.pseudo_inertia`, `dr.geom_friction`); radius via a geom-size DR at startup | reuse. The spawn is new: distance and bearing around the robot, rolling balls, `force_ball_close`. `kick_ball_position` helps with the frame maths |
| Kick detection, sole distances, foot contact | kinematic, from `body_link_pos/quat_w` of the ankle-roll links with the four corners (§0). Do not use the ball contact sensor, to stay exact. B-Human's contact is "a corner within 1 cm of the ground" | new helpers; `ball_contact_sensor` optional for diagnostics |
| Observations, 59 + 16 | groups "actor" and "critic" (critic = actor + privileged, 75), no history | new terms. Simple Gaussian noise via `ObservationTermCfg(noise=GaussianNoiseCfg(std=...))` for gravity, gyro, joint position and velocity. Ball noise (distance-scaled, odometry, shared current/previous, velocity x U[0, 2], freeze, delay) is computed inside the command term |
| Rewards | `RewardTermCfg`. mjlab also multiplies by dt (reward_manager.py 34-44), so the weights carry over 1:1 | reuse `mdp.feet_distance` (min 0.192), `feet_roll_l2`, `feet_yaw_diff_l2`, `torque_tiredness` (with URDF efforts), `positive_power`, `trunk_height_l2` (0.50), `lin_vel_z_l2` (B-Human filters it in the body frame). The `collision` term needs a contact sensor on the penalized bodies, the ball included (`body_ground_contact_sensor` only covers the ground). The ball terms, feet_swing, feet_height, ground_pressure, gait_phase_factor, root_acc and actions_in_range are new |
| Terminations | `TerminationTermCfg`: root velocity^2 > 400; a latched low-trunk counter (> 5 steps); per-ball 30 s and kick count > 3 as `time_out=True` | new (small). The pseudo-time-out without a reset can be dropped: gamma 0.98 is about a 1 s horizon |
| DR | `EventTermCfg`. Reset: `dr.pd_gains` (scale; split into ankles and hip rolls), `dr.encoder_bias` (check that it shifts the observation and the target like `dof_pos_offset`; B-Human's is Gaussian per joint group), `reset_root_state_uniform` / `reset_joints_by_offset`. Startup: `dr.pseudo_inertia` (trunk x [0.8, 1.2]), `dr.body_com_offset` (+-0.10 m!), `dr.joint_friction` (U[0, 2] as frictionloss: physically close to their torque-side Coulomb term). Interval with `is_global_time=True`: `push_by_setting_velocity` every 3 s (N(0, 0.3)), `apply_external_force_torque` every 5 s for 2 s | reuse the `add_robot_dr` structure with B-Human's ranges (ours are narrower: COM +-2-3 cm, gains +-10 %) |
| Ground friction | feet get contact priority (`robot.get_spec(foot_priority=True)`), and foot friction U[0.3, 1.0] per episode (`dr.geom_friction`, as in `add_robot_dr`'s `foot_friction`) | reuse. MuJoCo takes the max of the two geoms, or the higher-priority geom's friction; PhysX averaged them, but their trimesh used the terrain's alone |
| Ball roll | IsaacGym: body linear damping 0.75 and angular 0.5 (exponential decay, about 0.75 s^-1) on a patch friction. MuJoCo: no body damping. Use `condim=6` rolling friction (ours is 0.003, which gives about 0.003 g/(1.4 r) = 0.27 m/s^2 for a solid size-1 ball, close to their 0.3 m/s^2 model). For their exponential decay, scale the ball velocity by exp(-0.75 dt) in the command term. Better: fit to a real ball roll-out | decide; the reward does not depend on the roll |
| Restitution and contact | PhysX ball restitution 0.1, contact offset 1-2 cm, TGS 4/1. MuJoCo soft contacts (`solref`/`solimp`), no margin. The kick event and distances are kinematic, so only the strike physics differs | tune `solref` for a slight bounce if needed |
| Terrain | mjlab terrain generator: random-rough (+-3.75 cm) and boxes (2 cm), 60 % flat, or a plane first | config |
| PPO | `RslRlOnPolicyRunnerCfg`: num_steps_per_env 24, gamma 0.98, lam 0.95, clip 0.2, adaptive schedule with desired_kl 0.01, `max_grad_norm` 1, actor 256-128-128, critic 256-256-128, ELU, `obs_normalization=False`, init_std exp(-2) | new PPO subclass like `kick_train.KickPPO`: the entropy-range loss and bound loss, LR bounds (rsl_rl hard-codes [1e-5, 1e-2]), optionally full-batch epochs (num_learning_epochs 20, num_mini_batches 1). Value clipping off. `rsl_rl` `symmetry_cfg` gives mirrored augmentation and a mirror loss if wanted (B-Human's kick does not use it) |
| Pretrained init | load `K1_kick_inner.pth` / `K1_walk_start_for_kick.pth` into the rsl_rl MLPs (actor.0/2/4/6 have the same layout; logstd goes to the std parameter) | new loader, small. A faithful environment can then fine-tune B-Human's kick directly in MuJoCo |
| Our clip-tracking kick (kick.py, kick_rewards.py, gating.py, gated.py, kick_clip.py) | not needed: B-Human is a single policy with no reference motion | not reused |

Other things to get right:
- Isaac quaternions are xyzw; mjlab's are wxyz.
- The sole origin is (0, 0, -0.038) in the foot frame. Our `SOLE_POS` (0.026, 0, -0.038) is the box centre.
- Use B-Human's default pose (-0.2 / 0.4 / -0.25), not Booster's.
- The joint-velocity observation is the 2 ms finite difference, not `qvel`; it can be read from the actuator's buffer.
- `heavy_ball` is drawn at creation in Isaac. In mjlab, make it a reset event so a curriculum can raise it. At p = 1e-4
  only about 0.4 of 4096 envs would be heavy anyway.

## 7. Curriculum (envs/readme.md "Training kick"; the README numbers "3)" twice, so there are 7 steps)

Values left of the arrow are the yaml's initial values; right are the targets from the readme or yaml comments. "+"
means "and keep everything before".

| stage | parameter changes |
|---|---|
| S1 | defaults, from `K1_walk_start_for_kick.pth`. Train "until it kicks somewhat accurately, strong and scaled" |
| S2 | `target_sole_yaw_angle` 0 -> 1.5705; `ball_sole_yaw` weight 0 -> 25; `disable_sole_yaw_direction_penalty` -> true; `disable_deviation_flag` -> false; ball-noise minimum x and y -> 0.03 (the yaml already has 0.03) |
| S3 | `ball_walk_speed` 2 -> 1; `ball_sole_yaw` -> 15; entropy range -> [-15, -14]; LR minimum -> 1e-5; `target_sole_yaw_sigma` 1 -> 0.1 "in multiple steps" |
| S4 | `disable_sole_yaw_direction_penalty` -> false; `ball_sole_yaw` -> 5; `kick_direction_negative_factor` 0.1 -> 3; `ball_walk_target_overshoot` -100 -> -10; `feet_swing` 3 -> 0.75 |
| S5 | `kick_direction_sigma_range` 1 -> 0.75; `kick_direction_sigma_just_hit` 1 -> 0.5 |
| S6 | `ball_sole_yaw` -> 0; `kick_direction_sigma_range` -> 0.25 -> 0.2 (optionally 0.15 -> 0.1 -> 0.05); `desired_kl` -> 0.003; `random_ball_distance_reset` 5e-5 -> 5e-4; `ball_walk_speed` -> 1.0; entropy -> [-16.6, -16.5] |
| S7 | at 10 % of the final value, then the final value, "for a few hundred episodes": `ball_kick_direction` 10 -> 5; `random_ball_reset` -> [0.01, 0.02, 0.02]; `reset_ball_request` -> 5e-3; `add_ball_vel` and `add_ball_vel_in_direction` -> 1e-4; `heavy_ball` -> 1e-5 -> 1e-4; `ball_walk_speed` -> 0.75; `kick_pose_increase_value` 0.025 -> 0.2; `ball_distance_offset` 0.3 -> 0.7; `ball_rotation_offset` 0.1 -> 0.2 |

Mentioned only in yaml comments, with no stage: `ball_velocity_range_sigma_scale` 1 -> 0.5 (final);
`ball_walk_target_overshoot` finally 0; torque-related weights reduced by 50-90 %; `dof_vel` down to -1e-5;
`actions_in_range` and `action_pos_limits` down to 0. T1 tip: if it kicks with one leg only, use
`ball_kick_velocity_strong` 4 and `ball_kick_velocity` 8 until both legs kick.

### Automating it in mjlab
- A `CurriculumTermCfg` "bhuman_stages" with a stage index, like `kick_curriculum.kick_speed`: a window of N finished
  kicks, then a gate, then the next stage. Each stage is a dict of reward weights (set `term_cfg.weight`), reward
  params, command-term params (direct attributes on the command term) and event params.
  `mdp.reward_curriculum`-style step thresholds work as a fallback.
- PPO-side values (entropy range, desired_kl, LR minimum) are read from that stage by the PPO subclass each update. Put
  the stage on `env.unwrapped` or in a shared object.
- "Multiple steps" (the sigma schedules) become geometric interpolation inside a stage, advanced each time the gate
  passes again.
- S7's "10 % then final" becomes two sub-stages.
- Suggested gates over about 4000 kicks (README: "do not move on too early"):
  - falls < 5 %;
  - median \|direction error\| at the kick below a bound tied to the current sigma (e.g. < sqrt(sigma));
  - strong-kick median v_kick > 2.5 m/s, and normal-kick median \|v_kick - v*\| < 0.5 m/s;
  - both feet used at least 30 % each;
  - kicks per episode near 4.
  Log those metrics through the command term (`metrics`).
