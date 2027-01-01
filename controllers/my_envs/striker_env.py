"""
StrikerRLEnv — unified environment for benchmarking
=====================================================

Changes in this version
------------------------
- Defenders reset to random positions within the attacking half (x > 0)
  every episode instead of fixed spawn points. This prevents all
  algorithms from overfitting to one specific defensive configuration
  and makes trained policies more robust.
- Ball support is automatic: if the world contains a node DEF'd "Ball"
  (worlds/football_ball.wbt) the env runs in BALL MODE, otherwise
  (worlds/football.wbt) it runs exactly as the ball-less version did.

Ball mode
----------
  - The ball starts at the striker's dribbler on every reset.
  - Dribbler: while the ball is within 0.1 m and ~29 deg of the front, it
    is pulled toward a notch 0.05 m ahead of the robot.
  - Progress, beaten-defender, goal and out-of-bounds are all judged on
    the BALL's position instead of the robot's.
  - Extra reward: +0.3 per step while dribbling.
  - Defender counts as beaten when ball x > defender x + 0.15
    (ball-less: robot x > defender x + 0.1).

Compatible with:
  BC        — continuous Box, no env interaction during training
  PPO       — continuous Box
  GAIL      — continuous Box
  IQL       — continuous Box (offline, no env interaction during training)
  IQ-Learn  — continuous Box (pass index_to_action result to step)
  DQN       — Discrete(9)  via  StrikerRLEnv(discrete=True)

Usage
------
    env = StrikerRLEnv()               # continuous — BC, PPO, GAIL, IQL, IQ-L
    env = StrikerRLEnv(discrete=True)  # discrete   — DQN

Action conventions
-------------------
  Continuous: action = [gas, steer]  both in [-1, 1]
  Discrete  : action = int 0-8, mapped via ACTION_SET below

Observation (15 dims)
----------------------
  [0]     goal_dist              — distance to goal centre
  [1]     sin(goal_angle)        — goal direction relative to heading
  [2]     cos(goal_angle)
  [3]     self_vx                — estimated robot velocity x
  [4]     self_vy                — estimated robot velocity y
  [5-9]   nearest defender       — dist, sin, cos, rel_vx, rel_vy
  [10-14] second nearest defender

Observation v2 (19 dims) — opt-in via StrikerRLEnv(obs_version=2)
-------------------------------------------------------------------
v1 (above) stays the default so existing expert data and checkpoints
keep working. v2 fixes three problems with v1:
  - the robot could not see its own position/heading, so it could not
    know how close the sidelines (out of bounds) were
  - self velocity was scaled by 0.02 (~0.006), tiny next to distances
  - defender velocities were in world frame while angles were in robot
    frame; defenders were sorted by distance, so the marker (type-1) and
    the goal guard (type-2) swapped slots and were indistinguishable

  [0]     goal_dist
  [1]     sin(goal_angle)                         ← negated on mirror
  [2]     cos(goal_angle)
  [3]     v_forward / MAX_SPEED
  [4]     w / TURN_BIAS                           ← negated on mirror
  [5]     pos_x / 2.0
  [6]     pos_y / 1.3                             ← negated on mirror
  [7]     sin(heading)                            ← negated on mirror
  [8]     cos(heading)
  [9-13]  defender1 (marker): dist, sin, cos,
          rel_v_forward, rel_v_lateral            ← sin, rel_v_lateral negated
  [14-18] defender2 (goal guard): same layout     ← sin, rel_v_lateral negated
  Relative velocities are in the robot frame, divided by MAX_SPEED.
  Slot order is fixed (defender1, defender2), not sorted by distance.

Observation v3 (24 dims) — opt-in via StrikerRLEnv(obs_version=3)
-------------------------------------------------------------------
Needs a ball in the world. v1 and v2 do not contain the ball, so with
them the policy cannot tell whether it still has it. v3 = v2 plus:
  [19]    ball distance
  [20]    sin(ball_angle)                         ← negated on mirror
  [21]    cos(ball_angle)
  [22]    ball rel_v_forward / MAX_SPEED
  [23]    ball rel_v_lateral / MAX_SPEED          ← negated on mirror

MIRROR_OBS_INDICES[version] lists the indices to negate when mirroring
a transition across the x-axis (left/right flip).

Reward v2 — opt-in via StrikerRLEnv(reward_version=2)
-------------------------------------------------------
v1 (below) stays the default. With v1, timing out costs nothing while
going out of bounds costs -100, so stalling until the time limit is a
"safe" local optimum; and beating both defenders (+100) pays as much as
scoring. v2 changes only these terms:
  Defender beaten   :  +25 per defender (v1: +50)
  Goal scored       :  +100 + GOAL_BONUS_V2 (+100) = +200 total
  Timeout           :  TIMEOUT_PENALTY_V2 (-50) on the truncating step
Everything else is identical to v1.

step() info
------------
  info["is_success"] — True when the episode ended with a goal.

Defender spawn zone (attacking half)
--------------------------------------
  x : [0.2,  2.2]   — in front of striker's starting position
  y : [-1.2, 1.2]   — inside field width
  z : preserved from initial Webots scene (ground height)

  Minimum separation of 0.4 m between any two defenders enforced via
  rejection sampling so they never spawn on top of each other.

Reward function
-----------------
  Progress          :  clip(progress, -0.5, 0.5) * 20
  Defender beaten   :  +50 per defender passed (robot x > defender x + 0.15)
  Goal scored       :  +100,  terminated=True  (robot enters goal zone)
  Collision         :  -5 per step in contact with a defender
  Idle penalty      :  -0.5 per step (gas < 0.1 and steer < 0.1)
  Facing wrong way  :  -2.0 per step (cos_theta < 0)
  Out of bounds     :  -100, terminated=True
  Time step tax     :  -0.2 per step
  Timeout           :  truncated=True  (NOT terminated)
"""

import sys
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from controller import Supervisor


# ──────────────────────────────────────────────────────────────────────────────
# Discrete action set
# ──────────────────────────────────────────────────────────────────────────────

ACTION_SET = np.array([
    [-1., -1.], [-1.,  0.], [-1., +1.],
    [ 0., -1.], [ 0.,  0.], [ 0., +1.],
    [+1., -1.], [+1.,  0.], [+1., +1.],
], dtype=np.float32)

# ── Observation layouts ───────────────────────────────────────────────────────
OBS_DIMS = {1: 15, 2: 19, 3: 24}

# Indices to negate when mirroring an observation left/right (y → -y)
MIRROR_OBS_INDICES = {
    1: [1, 4, 6, 9, 11, 14],
    2: [1, 4, 6, 7, 10, 13, 15, 18],
    3: [1, 4, 6, 7, 10, 13, 15, 18, 20, 23],
}

# ── Reward v2 terms (only used when reward_version=2) ─────────────────────────
BEATEN_BONUS_V2    =  25.0    # v1: 50
GOAL_BONUS_V2      = 100.0    # added on top of the v1 +100 goal reward
TIMEOUT_PENALTY_V2 = -50.0    # v1: 0

# ── Defender random spawn bounds ──────────────────────────────────────────────
DEF_X_MIN   =  0.0
DEF_X_MAX   =  2.0
DEF_Y_MIN   = -1.3
DEF_Y_MAX   =  1.3
DEF_MIN_SEP =  0.4   # minimum distance between any two defenders at spawn


class StrikerRLEnv(gym.Env):

    def __init__(self, discrete: bool = False, obs_version: int = 1,
                 reward_version: int = 1):
        super().__init__()

        if obs_version not in OBS_DIMS:
            raise ValueError(f"obs_version must be one of {list(OBS_DIMS)}")
        if reward_version not in (1, 2):
            raise ValueError("reward_version must be 1 or 2")
        self.discrete       = discrete
        self.obs_version    = obs_version
        self.reward_version = reward_version
        self.robot    = Supervisor()
        self.timestep = int(self.robot.getBasicTimeStep())

        # ── action space ─────────────────────────────────────────────
        if discrete:
            self.action_space = spaces.Discrete(9)
        else:
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(2,), dtype=np.float32
            )

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIMS[obs_version],),
            dtype=np.float32
        )

        # ── motors ───────────────────────────────────────────────────
        self.left_motor  = self.robot.getDevice("left wheel motor")
        self.right_motor = self.robot.getDevice("right wheel motor")
        self.left_motor.setPosition(float('inf'))
        self.right_motor.setPosition(float('inf'))
        self.left_motor.setVelocity(0.0)
        self.right_motor.setVelocity(0.0)

        # ── sensors ───────────────────────────────────────────────────
        self.gps     = self.robot.getDevice("gps")
        self.compass = self.robot.getDevice("compass")
        self.gps.enable(self.timestep)
        self.compass.enable(self.timestep)

        # ── scene nodes ───────────────────────────────────────────────
        self.striker_node      = self.robot.getSelf()
        self.robot_trans_field = self.striker_node.getField("translation")
        self.robot_rot_field   = self.striker_node.getField("rotation")

        self.init_robot_pos = self.robot_trans_field.getSFVec3f()
        self.init_robot_rot = self.robot_rot_field.getSFRotation()

        # ── ball (optional — see "Ball mode" in the module docstring) ──
        self.ball_node = self.robot.getFromDef("Ball")
        self.has_ball  = self.ball_node is not None
        if self.has_ball:
            self.ball_trans_field = self.ball_node.getField("translation")
            # Start the ball just ahead of the striker, along its heading
            rot = self.striker_node.getOrientation()
            self.init_ball_pos = [
                self.init_robot_pos[0] + 0.06 * rot[0],
                self.init_robot_pos[1] + 0.06 * rot[3],
                self.ball_trans_field.getSFVec3f()[2],
            ]
        elif obs_version == 3:
            raise ValueError("obs_version=3 needs a ball: open worlds/football_ball.wbt")

        # ── defenders ─────────────────────────────────────────────────
        # Store both the node (velocity/position reads) and the
        # translation field (teleport on reset). The z-coordinate is
        # captured once from the scene so defenders stay on the ground.
        self.defenders        = []
        self.def_trans_fields = []
        self.def_init_z       = []

        for i in range(1, 3):
            node = self.robot.getFromDef(f"defender{i}")
            if node is not None:
                tf = node.getField("translation")
                self.defenders.append(node)
                self.def_trans_fields.append(tf)
                self.def_init_z.append(tf.getSFVec3f()[2])


        # ── parameters ───────────────────────────────────────────────
        self.MY_GOAL_CENTER = [2.0, 0.0]
        self.MAX_SPEED      = 0.3  # m/s
        self.TURN_BIAS      = 4.0  # rad/s
        self.WHEEL_RADIUS   = 0.02
        self.AXLE_LENGTH    = 0.052
        self.ACCEL          = 0.2
        self.INNER_STEPS    = 8
        self.DRIBBLER_OFFSET = 0.05  # m, notch position ahead of the robot
        self.DRIBBLER_PULL   = 15.0  # strength of the sticky effect

        # ── runtime state ─────────────────────────────────────────────
        self.v_curr           = 0.0
        self.w_curr           = 0.0
        self.step_count       = 0
        self.prev_goal_dist   = 0.0   # distance to goal of the ball (or robot if no ball)
        self.beaten_defenders = set()

    # ──────────────────────────────────────────────────────────────────
    # Ball
    # ──────────────────────────────────────────────────────────────────

    def _scoring_pos(self):
        """Position that scores / goes out: the ball, or the robot if no ball."""
        return self.ball_node.getPosition() if self.has_ball else self.gps.getValues()

    def _apply_dribbler(self) -> bool:
        """Pull the ball into the notch if it is close and in front."""
        pos      = self.gps.getValues()
        comp     = self.compass.getValues()
        heading  = np.arctan2(comp[0], comp[1])
        ball_pos = self.ball_node.getPosition()

        dx = ball_pos[0] - pos[0]
        dy = ball_pos[1] - pos[1]
        angle_diff = (np.arctan2(dy, dx) - heading + np.pi) % (2 * np.pi) - np.pi
        if np.hypot(dx, dy) >= 0.1 or abs(angle_diff) >= 0.5:
            return False

        notch_x = pos[0] + np.cos(heading) * self.DRIBBLER_OFFSET
        notch_y = pos[1] + np.sin(heading) * self.DRIBBLER_OFFSET
        self.ball_node.setVelocity([
            (notch_x - ball_pos[0]) * self.DRIBBLER_PULL,
            (notch_y - ball_pos[1]) * self.DRIBBLER_PULL,
            0.0, 0.0, 0.0, 0.0,
        ])
        return True

    # ──────────────────────────────────────────────────────────────────
    # Defender randomisation
    # ──────────────────────────────────────────────────────────────────

    def _randomise_defenders(self):
        """
        Place each defender at a random position in the attacking half.

        Uses rejection sampling to enforce DEF_MIN_SEP between defenders.
        Caps at 100 attempts per defender to avoid infinite loops on
        very crowded configurations — in practice 3 defenders in the
        zone above always converge within a handful of tries.
        """
        placed = []   # accepted (x, y) positions so far

        for tf, z in zip(self.def_trans_fields, self.def_init_z):
            for _ in range(100):
                x = np.random.uniform(DEF_X_MIN, DEF_X_MAX)
                y = np.random.uniform(DEF_Y_MIN, DEF_Y_MAX)

                too_close = any(
                    np.hypot(x - px, y - py) < DEF_MIN_SEP
                    for px, py in placed
                )
                if not too_close:
                    break

            tf.setSFVec3f([x, y, z])
            placed.append((x, y))

        # Kill residual velocity so defenders don't slide after teleport
        for node in self.defenders:
            node.setVelocity([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # ──────────────────────────────────────────────────────────────────
    # Reset
    # ──────────────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.robot_trans_field.setSFVec3f(self.init_robot_pos)
        self.robot_rot_field.setSFRotation(self.init_robot_rot)

        if self.has_ball:
            self.ball_trans_field.setSFVec3f(self.init_ball_pos)
            self.ball_node.setVelocity([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        # Randomise defender positions every episode
        self._randomise_defenders()

        self.robot.simulationResetPhysics()
        self.robot.step(self.timestep)

        self.v_curr           = 0.0
        self.w_curr           = 0.0
        self.step_count       = 0
        self.beaten_defenders = set()

        # Initialise previous distance to goal from the spawn position
        rp = (self.ball_node.getPosition() if self.has_ball
              else self.robot_trans_field.getSFVec3f())
        self.prev_goal_dist = np.hypot(
            self.MY_GOAL_CENTER[0] - rp[0],
            self.MY_GOAL_CENTER[1] - rp[1],
        )

        return self._get_obs(), {}

    # ──────────────────────────────────────────────────────────────────
    # Observation
    # ──────────────────────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        if self.obs_version >= 2:
            return self._get_obs_v2()

        pos     = self.gps.getValues()
        comp    = self.compass.getValues()
        heading = np.arctan2(comp[0], comp[1])

        est_v   = self.v_curr * 0.02
        self_vx = est_v * np.cos(heading)
        self_vy = est_v * np.sin(heading)

        gdx        = self.MY_GOAL_CENTER[0] - pos[0]
        gdy        = self.MY_GOAL_CENTER[1] - pos[1]
        goal_dist  = np.hypot(gdx, gdy)
        goal_angle = np.arctan2(gdy, gdx) - heading

        def_feats = []
        for d in self.defenders:
            dp     = d.getPosition()
            dv     = d.getVelocity()
            ddx    = dp[0] - pos[0]
            ddy    = dp[1] - pos[1]
            ddist  = np.hypot(ddx, ddy)
            dangle = np.arctan2(ddy, ddx) - heading
            def_feats.append({
                "dist":   ddist,
                "sin":    np.sin(dangle),
                "cos":    np.cos(dangle),
                "rel_vx": dv[0] - self_vx,
                "rel_vy": dv[1] - self_vy,
            })

        def_feats.sort(key=lambda x: x["dist"])
        _pad = {"dist": 10.0, "sin": 0.0, "cos": 1.0, "rel_vx": 0.0, "rel_vy": 0.0}
        d1   = def_feats[0] if len(def_feats) > 0 else _pad
        d2   = def_feats[1] if len(def_feats) > 1 else _pad

        return np.array([
            goal_dist, np.sin(goal_angle), np.cos(goal_angle),
            self_vx, self_vy,
            d1["dist"], d1["sin"], d1["cos"], d1["rel_vx"], d1["rel_vy"],
            d2["dist"], d2["sin"], d2["cos"], d2["rel_vx"], d2["rel_vy"],
        ], dtype=np.float32)

    def _get_obs_v2(self) -> np.ndarray:
        """v2 (19 dims) or v3 (v2 + 5 ball features) — see module docstring."""
        pos     = self.gps.getValues()
        comp    = self.compass.getValues()
        heading = np.arctan2(comp[0], comp[1])
        cos_h, sin_h = np.cos(heading), np.sin(heading)

        # Own velocity in world frame (m/s), used for relative velocities
        self_vx = self.v_curr * cos_h
        self_vy = self.v_curr * sin_h

        gdx        = self.MY_GOAL_CENTER[0] - pos[0]
        gdy        = self.MY_GOAL_CENTER[1] - pos[1]
        goal_dist  = np.hypot(gdx, gdy)
        goal_angle = np.arctan2(gdy, gdx) - heading

        feats = [
            goal_dist, np.sin(goal_angle), np.cos(goal_angle),
            self.v_curr / self.MAX_SPEED,
            self.w_curr / self.TURN_BIAS,
            pos[0] / 2.0,
            pos[1] / 1.3,
            sin_h, cos_h,
        ]

        def relative(node):
            """dist, sin, cos, forward / lateral relative velocity (robot frame)."""
            dp     = node.getPosition()
            dv     = node.getVelocity()
            ddx    = dp[0] - pos[0]
            ddy    = dp[1] - pos[1]
            dangle = np.arctan2(ddy, ddx) - heading
            # relative velocity, rotated from world frame into robot frame
            rvx    = dv[0] - self_vx
            rvy    = dv[1] - self_vy
            rv_fwd =  rvx * cos_h + rvy * sin_h
            rv_lat = -rvx * sin_h + rvy * cos_h
            return [
                np.hypot(ddx, ddy), np.sin(dangle), np.cos(dangle),
                rv_fwd / self.MAX_SPEED, rv_lat / self.MAX_SPEED,
            ]

        # Fixed slot order: defender1 (marker), defender2 (goal guard)
        for i in range(2):
            if i < len(self.defenders):
                feats += relative(self.defenders[i])
            else:
                feats += [10.0, 0.0, 1.0, 0.0, 0.0]

        if self.obs_version == 3:
            feats += relative(self.ball_node)

        return np.array(feats, dtype=np.float32)

    # ──────────────────────────────────────────────────────────────────
    # Step
    # ──────────────────────────────────────────────────────────────────

    def step(self, action):
        self.step_count += 1

        if self.discrete:
            gas, steer = ACTION_SET[int(action)]
        else:
            gas, steer = float(action[0]), float(action[1])

        v_target = gas   * self.MAX_SPEED
        w_target = steer * self.TURN_BIAS

        is_dribbling = False
        for _ in range(self.INNER_STEPS):
            self.v_curr += (v_target - self.v_curr) * self.ACCEL
            self.w_curr += (w_target - self.w_curr) * self.ACCEL

            # INVERSE KINEMATICS
            left_speed  = (self.v_curr - (self.w_curr * self.AXLE_LENGTH / 2.0)) / self.WHEEL_RADIUS
            right_speed = (self.v_curr + (self.w_curr * self.AXLE_LENGTH / 2.0)) / self.WHEEL_RADIUS

            left_speed  = np.clip(left_speed,  -21.0, 21.0)
            right_speed = np.clip(right_speed, -21.0, 21.0)
            self.left_motor.setVelocity(left_speed)
            self.right_motor.setVelocity(right_speed)

            if self.has_ball and self._apply_dribbler():
                is_dribbling = True

            if self.robot.step(self.timestep) == -1:
                sys.exit(0)

        # ── Read positions after inner steps ──────────────────────────
        pos       = self.gps.getValues()   # striker robot (collisions)
        score_pos = self._scoring_pos()    # ball, or robot if no ball

        dist_to_goal = np.hypot(
            self.MY_GOAL_CENTER[0] - score_pos[0],
            self.MY_GOAL_CENTER[1] - score_pos[1],
        )

        reward     = -0.2
        terminated = False
        truncated  = False
        is_success = False

        # Idle penalty
        if abs(gas) < 0.1 and abs(steer) < 0.1:
            reward -= 0.5

        obs       = self._get_obs()
        cos_theta = obs[2]

        # Progress reward: ball (or robot) moving toward the goal
        progress = self.prev_goal_dist - dist_to_goal
        reward  += np.clip(progress, -0.5, 0.5) * 20.0
        self.prev_goal_dist = dist_to_goal

        # Ball possession
        if is_dribbling:
            reward += 0.3

        # Penalty for facing away from goal
        if cos_theta < 0:
            reward -= 2.0

        # Collision penalty: robot too close to any defender
        for defender in self.defenders:
            def_pos     = defender.getPosition()
            dist_to_def = np.hypot(def_pos[0] - pos[0], def_pos[1] - pos[1])
            if dist_to_def < 0.1:
                reward -= 5.0
                break

        # Beaten-defender bonus: ball (or robot) has passed a defender
        beat_margin = 0.15 if self.has_ball else 0.1
        for idx, defender in enumerate(self.defenders):
            if idx not in self.beaten_defenders:
                def_pos = defender.getPosition()
                if score_pos[0] > def_pos[0] + beat_margin:
                    reward += BEATEN_BONUS_V2 if self.reward_version == 2 else 50.0
                    self.beaten_defenders.add(idx)

        # 1. GOAL CONDITION — ball (or robot) enters the goal zone
        if score_pos[0] > 2.0 and (-0.25 < score_pos[1] < 0.25):
            reward += 100.0
            if self.reward_version == 2:
                reward += GOAL_BONUS_V2
            terminated = True
            is_success = True

        # 2. OUT OF BOUNDS — ball (or robot) leaves the field
        elif (
            (score_pos[0] > 2.0 and score_pos[1] <= -0.25) or  # Missed goal (right side)
            (score_pos[0] > 2.0 and score_pos[1] >= 0.25)  or  # Missed goal (left side)
            (score_pos[0] < -2.0)                    or  # Went behind own baseline
            (score_pos[1] >  1.3)                    or  # Out on left sideline
            (score_pos[1] < -1.3)                        # Out on right sideline
        ):
            reward -= 100.0
            terminated = True

        if not terminated and self.step_count > 250:
            truncated = True
            if self.reward_version == 2:
                reward += TIMEOUT_PENALTY_V2

        return self._get_obs(), reward, terminated, truncated, {"is_success": is_success}