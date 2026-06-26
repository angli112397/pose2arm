"""Live demo: webcam → MediaPipe → RL policy → Isaac Sim dual-arm visualization.

Replaces the Gazebo + ROS2 pipeline entirely.
No ROS2 dependency; the RL policy runs as a plain PyTorch forward pass.

Usage:
    source ~/isaac_venv/bin/activate
    python3 demo_isaac_gui.py                           # webcam index 0
    python3 demo_isaac_gui.py --source 1                # webcam index 1
    python3 demo_isaac_gui.py --source videos/demo.mp4  # pre-recorded video
"""

# ── AppLauncher must be instantiated before any Isaac Sim imports ────────────
import argparse

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--source",     default="videos/sample_0p25x_24fps.mp4",
                     help="Webcam index (int) or video file path")
_parser.add_argument("--checkpoint", default="",
                     help="Path to best_agent.pt (auto-detected if blank)")
_args, _remaining = _parser.parse_known_args()

from isaaclab.app import AppLauncher
_launcher = AppLauncher(headless=False)
simulation_app = _launcher.app

# ── All other imports after Isaac Sim is live ────────────────────────────────
import sys
import threading
import time
from collections import deque
from pathlib import Path

# mediapipe lives in the pose2arm venv; add to sys.path if not already present.
# Use the running Python version so this works on 3.10, 3.11, etc.
_POSE2ARM_SITE = str(
    Path(__file__).resolve().parent / "venv" / "lib" /
    f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
)
if _POSE2ARM_SITE not in sys.path:
    sys.path.insert(1, _POSE2ARM_SITE)

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

from isaaclab.assets import Articulation
from isaaclab.sim import SimulationContext, SimulationCfg

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from extract_pose import POSE_MODEL_PATH
from openarm_live import OpenArmLiveController
from pose_constants import POSE_CONNECTIONS
from rl.robot_cfg import OPENARM_BI_CFG

# ── Auto-detect latest checkpoint ────────────────────────────────────────────
def _find_checkpoint() -> str:
    if _args.checkpoint:
        return _args.checkpoint
    log_root = REPO_ROOT / "logs" / "skrl" / "openarm_retarget"
    candidates = sorted(log_root.glob("*/checkpoints/best_agent.pt"))
    if not candidates:
        raise FileNotFoundError(
            "No best_agent.pt found. Train first: python3 train_retarget.py"
        )
    return str(candidates[-1])


# ── Policy (inference-only, same architecture as skrl GaussianMixin) ─────────
class _RetargetNet(nn.Module):
    """Shared trunk + policy head extracted from the skrl checkpoint."""
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(38, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 64),  nn.ELU(),
        )
        self.head = nn.Linear(64, 14)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(obs))


def _load_policy(ckpt_path: str, device: torch.device) -> _RetargetNet:
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)["policy"]
    net = _RetargetNet().to(device)
    net.trunk[0].weight.data = sd["net_container.0.weight"]
    net.trunk[0].bias.data   = sd["net_container.0.bias"]
    net.trunk[2].weight.data = sd["net_container.2.weight"]
    net.trunk[2].bias.data   = sd["net_container.2.bias"]
    net.trunk[4].weight.data = sd["net_container.4.weight"]
    net.trunk[4].bias.data   = sd["net_container.4.bias"]
    net.head.weight.data     = sd["policy_layer.weight"]
    net.head.bias.data       = sd["policy_layer.bias"]
    net.eval()
    return net


# ── Thread-safe latest-only mailbox ──────────────────────────────────────────
class _Mailbox:
    def __init__(self):
        self._lock  = threading.Lock()
        self._value = None
        self._status = "waiting for camera…"

    def put(self, value, status: str):
        with self._lock:
            self._value  = value
            self._status = status

    def get(self):
        with self._lock:
            return self._value, self._status


# ── MediaPipe background thread ───────────────────────────────────────────────
class MediaPipeThread(threading.Thread):
    """
    Reads frames from a webcam or video file, runs MediaPipe pose detection,
    retargets both arms, and writes the 24-D target observation into a mailbox.
    """

    def __init__(self, source: str, mailbox: _Mailbox, frame_mailbox: _Mailbox,
                 fps: float = 30.0):
        super().__init__(daemon=True, name="mediapipe")
        self.source        = source
        self.mailbox       = mailbox
        self.frame_mailbox = frame_mailbox
        self.fps           = fps
        self.running       = False
        self._ctrl_L = OpenArmLiveController(fps, side="left")
        self._ctrl_R = OpenArmLiveController(fps, side="right")
        self._frame_idx  = 0
        self._lm_lock    = threading.Lock()
        self._img_landmarks = None  # latest image-space landmarks for drawing

    @staticmethod
    def _draw_skeleton(frame: np.ndarray, landmarks) -> None:
        h, w = frame.shape[:2]
        for idx1, idx2 in POSE_CONNECTIONS:
            lm1, lm2 = landmarks[idx1], landmarks[idx2]
            if lm1.visibility > 0.4 and lm2.visibility > 0.4:
                cv2.line(frame,
                         (int(lm1.x * w), int(lm1.y * h)),
                         (int(lm2.x * w), int(lm2.y * h)),
                         (0, 230, 80), 2)
        for lm in landmarks:
            if lm.visibility > 0.4:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (255, 120, 0), -1)

    # Called from MediaPipe's internal thread
    def _on_result(self, result, _image, _timestamp_ms):
        # Save image-space landmarks for skeleton drawing
        if result.pose_landmarks:
            with self._lm_lock:
                self._img_landmarks = result.pose_landmarks[0]

        if not result.pose_world_landmarks:
            self.mailbox.put(None, "no pose detected")
            return

        wlm = result.pose_world_landmarks[0]
        world_lm = np.array(
            [[lm.x, lm.y, lm.z, lm.visibility] for lm in wlm],
            dtype=np.float32,
        )

        pt_L, status_L = self._ctrl_L.pose_target_from_world(world_lm)
        pt_R, status_R = self._ctrl_R.pose_target_from_world(world_lm)

        status = f"L:{status_L}  R:{status_R}"
        if pt_L is None or pt_R is None:
            self.mailbox.put(None, status)
            return

        # 24-D target obs = [upper_dir(3) fore_dir(3) wrist_pos(3) arm_plane(3)] × 2
        target_obs = np.concatenate([
            pt_L.upper_dir, pt_L.forearm_dir, pt_L.wrist_position, pt_L.arm_plane,
            pt_R.upper_dir, pt_R.forearm_dir, pt_R.wrist_position, pt_R.arm_plane,
        ]).astype(np.float32)
        self.mailbox.put(target_obs, "tracking")

    def run(self):
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=POSE_MODEL_PATH,
                delegate=BaseOptions.Delegate.CPU,
            ),
            running_mode=vision.RunningMode.LIVE_STREAM,
            num_poses=1,
            result_callback=self._on_result,
        )
        landmarker = vision.PoseLandmarker.create_from_options(options)

        src = int(self.source) if self.source.isdigit() else self.source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            print(f"[demo] ERROR: cannot open video source '{self.source}'", flush=True)
            return

        # Auto-detect FPS from video file
        detected_fps = cap.get(cv2.CAP_PROP_FPS)
        if detected_fps > 0:
            self.fps = detected_fps
            print(f"[demo] video FPS detected: {detected_fps:.1f}", flush=True)

        self.running = True
        period = 1.0 / self.fps
        t_next = time.monotonic()

        while self.running:
            ret, frame = cap.read()
            if not ret:
                if self.source.isdigit():
                    time.sleep(0.01)
                    continue
                break  # end of video file

            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms  = int(self._frame_idx * 1000 / self.fps)
            landmarker.detect_async(mp_img, ts_ms)

            # Draw skeleton overlay, then store RGBA for omni.ui
            with self._lm_lock:
                lm = self._img_landmarks
            if lm is not None:
                self._draw_skeleton(frame, lm)
            rgba = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
            self.frame_mailbox.put(rgba, "frame")

            self._frame_idx += 1
            t_next += period
            wait = t_next - time.monotonic()
            if wait > 0:
                time.sleep(wait)

        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
        self.running = False


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # ── Isaac Sim scene ───────────────────────────────────────────────────────
    sim = SimulationContext(SimulationCfg(dt=1.0 / 60.0, render_interval=1))

    light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    light_cfg.func("/World/Light", light_cfg)

    robot_cfg = OPENARM_BI_CFG.replace(prim_path="/World/Robot")
    robot = Articulation(robot_cfg)

    sim.reset()
    robot.reset()

    # Joint ordering: left [0-6], right [7-13]
    left_ids,  _ = robot.find_joints("openarm_left_joint[1-7]")
    right_ids, _ = robot.find_joints("openarm_right_joint[1-7]")
    arm_ids = left_ids + right_ids

    limits = robot.data.soft_joint_pos_limits[0, arm_ids, :]   # (14, 2)
    q_low  = limits[:, 0].to(device)
    q_high = limits[:, 1].to(device)

    def _scale(q):
        return 2.0 * (q - q_low) / (q_high - q_low + 1e-8) - 1.0

    def _unscale(a):
        return q_low + (a + 1.0) * 0.5 * (q_high - q_low)

    # ── Policy ────────────────────────────────────────────────────────────────
    ckpt_path = _find_checkpoint()
    policy = _load_policy(ckpt_path, device)
    print(f"[demo] policy loaded  → {ckpt_path}")

    # ── omni.ui video panel (inside Isaac Sim window) ────────────────────────
    import omni.ui as ui
    VID_W, VID_H = 640, 360
    video_window = ui.Window("Reference Video", width=VID_W, height=VID_H + 30,
                             flags=ui.WINDOW_FLAGS_NO_SCROLLBAR)
    with video_window.frame:
        image_provider = ui.ByteImageProvider()
        ui.ImageWithProvider(image_provider, width=VID_W, height=VID_H)

    # ── MediaPipe thread ──────────────────────────────────────────────────────
    mailbox       = _Mailbox()
    frame_mailbox = _Mailbox()
    mp_thread = MediaPipeThread(source=_args.source, mailbox=mailbox,
                                frame_mailbox=frame_mailbox)
    mp_thread.start()
    print(f"[demo] camera thread  → source='{_args.source}'")
    print("[demo] entering sim loop. Stand in front of the camera to control the robot.\n")

    # ── Sim loop ──────────────────────────────────────────────────────────────
    q_current    = torch.zeros(1, 14, device=device)
    q_target     = torch.zeros(1, 14, device=device)
    target_obs_t = None
    action_ema   = None
    EMA_ALPHA    = 0.4    # lower = smoother; 0.4 ≈ ~2-step lag at 30 Hz
    DECIMATION   = 2      # policy runs at 30 Hz (every 2 physics steps), matching training

    # Profiling counters (mirrors OpenArmIKForwarder pattern)
    _prof = {"infer_ms": deque(maxlen=300), "n_tracking": 0, "n_waiting": 0}
    step = 0

    while simulation_app.is_running():
        # Poll latest retargeted pose (non-blocking)
        target_np, status = mailbox.get()
        if target_np is not None:
            target_obs_t = torch.from_numpy(target_np).unsqueeze(0).to(device)

        # Run policy at 30 Hz (every DECIMATION physics steps)
        if step % DECIMATION == 0 and target_obs_t is not None:
            _t0 = time.monotonic()
            obs = torch.cat([target_obs_t, _scale(q_current)], dim=-1)  # (1, 38)
            with torch.no_grad():
                raw_action = policy(obs).clamp(-1.0, 1.0)
            # EMA smoothing to damp high-frequency jitter from policy STD explosion
            if action_ema is None:
                action_ema = raw_action.clone()
            else:
                action_ema = EMA_ALPHA * raw_action + (1.0 - EMA_ALPHA) * action_ema
            q_target = _unscale(action_ema)
            _prof["infer_ms"].append(1000.0 * (time.monotonic() - _t0))
            _prof["n_tracking"] += 1
        elif target_obs_t is None:
            _prof["n_waiting"] += 1

        robot.set_joint_position_target(q_target, joint_ids=arm_ids)
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim.cfg.dt)
        q_current = robot.data.joint_pos[:, arm_ids].clone()

        # Update reference video panel every 2 steps (30 Hz)
        if step % DECIMATION == 0:
            frame_rgba, _ = frame_mailbox.get()
            if frame_rgba is not None:
                h, w = frame_rgba.shape[:2]
                # Resize to panel dimensions if needed
                if w != VID_W or h != VID_H:
                    frame_rgba = cv2.resize(frame_rgba, (VID_W, VID_H))
                image_provider.set_bytes_data(
                    bytearray(frame_rgba.tobytes()), [VID_W, VID_H],
                    ui.TextureFormat.RGBA8_UNORM
                )

        simulation_app.update()

        if step % 300 == 0 and step > 0:
            infer = _prof["infer_ms"]
            infer_str = (f"infer {np.mean(infer):.1f}/{max(infer):.1f}ms mean/max"
                         if infer else "infer n/a")
            print(f"[demo] step {step:7d} | {status} | "
                  f"tracking={_prof['n_tracking']} waiting={_prof['n_waiting']} | {infer_str}",
                  flush=True)
        step += 1

    mp_thread.running = False
    simulation_app.close()


if __name__ == "__main__":
    main()
