"""Isaac Lab RL environment: dual OpenArm pose retargeting.

The agent controls 14 joint angles (7 per arm). Each episode samples one
target pose from the pre-extracted MediaPipe dance-video dataset. Reward
measures how closely the robot arm direction vectors and wrist positions
match the target using an exponential kernel (see reward.py rationale).

Isaac Lab handles:
  - Joint limit enforcement (via physics)
  - Inter-arm and self-collision (via mesh-based contact)
  - PD control simulation

We handle:
  - Batched FK on GPU to get [shoulder, elbow, wrist] per arm
  - Direction-vector + position reward
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from .fk_torch import fk_left, fk_right, normalize
from .robot_cfg import OPENARM_BI_CFG

# Home joint angles (bent-elbow seed, avoids straight-arm singularity)
_RIGHT_HOME = torch.tensor([0.0, 0.6, 0.0, 0.9, 0.0, 0.0, 0.0], dtype=torch.float32)
_LEFT_HOME  = torch.tensor([0.0, -0.6, 0.0, 0.9, 0.0, 0.0, 0.0], dtype=torch.float32)

# Reward kernel widths (from research survey)
_SIGMA_DIR = 0.3   # direction-vector L2 error (unit vectors, so 0–2 range)
_SIGMA_POS = 0.05  # wrist position error (metres)
_SIGMA_VEL = 0.3   # joint velocity smoothness (rad/s)

# target_obs layout per arm (12D × 2 = 24D total):
#   upper_dir(3)  fore_dir(3)  wrist_pos(3)  arm_plane(3)
# arm_plane is the normal to the shoulder-elbow-wrist plane: captures the
# "opening direction" of the elbow — the third DOF that direction vectors alone miss.
_TARGET_DIM = 24
_ARM_JOINTS = 14   # 7L + 7R
_OBS_DIM    = _TARGET_DIM + _ARM_JOINTS   # 38


@configclass
class OpenArmRetargetEnvCfg(DirectRLEnvCfg):
    # RL dims
    observation_space: int = _OBS_DIM
    action_space:      int = _ARM_JOINTS
    state_space:       int = 0

    # Sim: 60 Hz physics, policy at 30 Hz
    decimation:       int   = 2
    episode_length_s: float = 2.0
    sim: SimulationCfg = SimulationCfg(dt=1.0 / 60.0, render_interval=2)

    # Robot
    robot_cfg: ArticulationCfg = OPENARM_BI_CFG.replace(
        prim_path="/World/envs/env_.*/Robot"
    )

    # Scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=256, env_spacing=2.0, replicate_physics=True
    )

    # Path to the pre-extracted pose dataset (relative to repo root)
    pose_dataset_path: str = "data/rl_poses.npz"

    # Reset: small random perturbation around home pose (radians)
    home_noise_std: float = 0.05


class OpenArmRetargetEnv(DirectRLEnv):
    cfg: OpenArmRetargetEnvCfg

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def __init__(self, cfg: OpenArmRetargetEnvCfg,
                 render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Joint index tensors (set after robot is spawned in _setup_scene)
        self._left_ids: list[int]  = []
        self._right_ids: list[int] = []
        self._arm_ids:   list[int] = []

        # Resolved after super().__init__
        self._left_ids, _  = self.robot.find_joints("openarm_left_joint[1-7]")
        self._right_ids, _ = self.robot.find_joints("openarm_right_joint[1-7]")
        self._arm_ids = self._left_ids + self._right_ids

        # Joint limits for action unscaling  (N_arm_joints, 2)
        limits = self.robot.data.soft_joint_pos_limits[0, self._arm_ids, :]  # (14, 2)
        self._q_low  = limits[:, 0]   # (14,)
        self._q_high = limits[:, 1]   # (14,)

        # Load target-pose dataset
        dataset_path = REPO_ROOT / cfg.pose_dataset_path
        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Pose dataset not found at {dataset_path}. "
                "Run: python3 scripts/prepare_rl_poses.py --input videos/sample.mp4"
            )
        raw = np.load(dataset_path)
        self._pose_bank = torch.tensor(
            raw["target_obs"], dtype=torch.float32, device=self.device
        )  # (M, 18)
        print(f"[OpenArmRetargetEnv] loaded {len(self._pose_bank)} target poses from {dataset_path}")

        # Current episode targets, one per env  (N_envs, 18)
        self._target = torch.zeros(
            self.num_envs, _TARGET_DIM, device=self.device, dtype=torch.float32
        )
        # Previous joint angles for smoothness reward  (N_envs, 14)
        self._prev_q = torch.zeros(
            self.num_envs, _ARM_JOINTS, device=self.device, dtype=torch.float32
        )
        # Home poses broadcast-ready
        home = torch.cat([_LEFT_HOME, _RIGHT_HOME]).to(self.device)   # (14,)
        self._home = home.unsqueeze(0).expand(self.num_envs, -1)       # (N, 14)

    # ------------------------------------------------------------------
    # Isaac Lab mandatory overrides
    # ------------------------------------------------------------------

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot_cfg)
        self.scene.articulations["robot"] = self.robot
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[])
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        # actions ∈ [-1, 1]  →  joint angles within actual limits
        self._actions = self._unscale_actions(actions.clamp(-1.0, 1.0))

    def _apply_action(self) -> None:
        self.robot.set_joint_position_target(self._actions, joint_ids=self._arm_ids)

    def _get_observations(self) -> dict:
        q_norm = self._scale_joints(
            self.robot.data.joint_pos[:, self._arm_ids]
        )  # (N, 14) in [-1, 1]
        obs = torch.cat([self._target, q_norm], dim=-1)  # (N, 32)
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        q = self.robot.data.joint_pos[:, self._arm_ids]   # (N, 14)
        q_vel = self.robot.data.joint_vel[:, self._arm_ids]
        reward = _compute_reward(
            q[:, :7],  q[:, 7:],   # left / right joint angles
            q_vel,
            self._target,
            self._prev_q,
        )
        self._prev_q = q.clone()
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        terminated = torch.zeros_like(time_out)
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)

        n = len(env_ids)

        # Sample new target poses
        idx = torch.randint(0, len(self._pose_bank), (n,), device=self.device)
        self._target[env_ids] = self._pose_bank[idx]

        # Reset joints to home + small noise
        noise = torch.randn(n, _ARM_JOINTS, device=self.device) * self.cfg.home_noise_std
        q_reset = (self._home[env_ids] + noise).clamp(
            self._q_low, self._q_high
        )
        q_vel_zero = torch.zeros_like(q_reset)

        # Write to sim (all joints; non-arm joints keep default)
        joint_pos_all = self.robot.data.default_joint_pos[env_ids].clone()
        joint_vel_all = self.robot.data.default_joint_vel[env_ids].clone()

        for local_i, arm_jid in enumerate(self._arm_ids):
            joint_pos_all[:, arm_jid] = q_reset[:, local_i]
            joint_vel_all[:, arm_jid] = 0.0

        self.robot.write_joint_state_to_sim(joint_pos_all, joint_vel_all, None, env_ids)

        # Reset root pose
        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += self.scene.env_origins[env_ids]
        self.robot.write_root_pose_to_sim(root_state[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root_state[:, 7:], env_ids)

        self._prev_q[env_ids] = q_reset

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _unscale_actions(self, a: torch.Tensor) -> torch.Tensor:
        """[-1, 1] → actual joint-angle range."""
        return self._q_low + (a + 1.0) * 0.5 * (self._q_high - self._q_low)

    def _scale_joints(self, q: torch.Tensor) -> torch.Tensor:
        """Actual joint angles → [-1, 1]."""
        return 2.0 * (q - self._q_low) / (self._q_high - self._q_low).clamp(min=1e-6) - 1.0


# ------------------------------------------------------------------
# Reward (module-level so it can be @torch.jit.script later)
# ------------------------------------------------------------------

def _dir_reward(actual: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Exponential reward for direction-vector alignment.
    Both inputs are (N, 3); returns (N,) in [0, 1].
    Squared L2 error between unit vectors = 2(1 - cos θ), range [0, 4].
    """
    err = torch.sum((normalize(actual) - target) ** 2, dim=-1)
    return torch.exp(-err / (2.0 * _SIGMA_DIR ** 2))


def _pos_reward(actual: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Exponential reward for 3-D position matching. Returns (N,) in [0, 1]."""
    err = torch.sum((actual - target) ** 2, dim=-1)
    return torch.exp(-err / (2.0 * _SIGMA_POS ** 2))


def _smooth_reward(q_vel: torch.Tensor) -> torch.Tensor:
    """Penalise high joint velocities. Returns (N,) in [0, 1]."""
    err = torch.sum(q_vel ** 2, dim=-1)
    return torch.exp(-err / (2.0 * _SIGMA_VEL ** 2))


def _compute_reward(
    q_left:   torch.Tensor,   # (N, 7)
    q_right:  torch.Tensor,   # (N, 7)
    q_vel:    torch.Tensor,   # (N, 14)
    target:   torch.Tensor,   # (N, 24)
    prev_q:   torch.Tensor,   # (N, 14) unused (q_vel already carries this)
) -> torch.Tensor:
    # FK  →  elbow + wrist positions for each arm
    elbow_L, wrist_L = fk_left(q_left)     # (N, 3) each
    elbow_R, wrist_R = fk_right(q_right)

    zero = torch.zeros_like(elbow_L)        # shoulder = base origin

    # Actual direction vectors and arm-plane normals
    upper_L = elbow_L - zero
    fore_L  = wrist_L - elbow_L
    upper_R = elbow_R - zero
    fore_R  = wrist_R - elbow_R
    plane_L = torch.linalg.cross(upper_L, fore_L)   # arm-plane normal
    plane_R = torch.linalg.cross(upper_R, fore_R)

    # Target slices  (12D per arm: upper fore wrist plane)
    t_upper_L = target[:, 0:3]
    t_fore_L  = target[:, 3:6]
    t_wrist_L = target[:, 6:9]
    t_plane_L = target[:, 9:12]
    t_upper_R = target[:, 12:15]
    t_fore_R  = target[:, 15:18]
    t_wrist_R = target[:, 18:21]
    t_plane_R = target[:, 21:24]

    # Weights: upper 0.25 + fore 0.20 + plane 0.15 + wrist 0.10 (per arm × 2) + smooth 0.05
    r = (
        0.25 * _dir_reward(upper_L, t_upper_L)
      + 0.25 * _dir_reward(upper_R, t_upper_R)
      + 0.20 * _dir_reward(fore_L,  t_fore_L)
      + 0.20 * _dir_reward(fore_R,  t_fore_R)
      + 0.15 * _dir_reward(plane_L, t_plane_L)
      + 0.15 * _dir_reward(plane_R, t_plane_R)
      + 0.10 * _pos_reward(wrist_L, t_wrist_L)
      + 0.10 * _pos_reward(wrist_R, t_wrist_R)
      + 0.05 * _smooth_reward(q_vel)
    )
    # weights sum to 1.45 → normalise to [0, 1]
    return r / 1.45
