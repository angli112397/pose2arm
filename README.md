# pose2arm

Real-time human arm motion retargeting onto a dual OpenArm v2.0 robot.
Two inference paths share the same MediaPipe + retargeting front-end:

| Path | Controller | Visualisation | Use case |
|------|-----------|---------------|----------|
| **RL (primary)** | PPO policy (`best_agent.pt`) | Isaac Sim GUI | Sim demo, development |
| **IK (hardware)** | C++/Eigen pose-likeness IK | Gazebo + ROS2 | Real-robot deployment |

---

## Pipeline

```
video / webcam
  → MediaPipe PoseLandmarker (LIVE_STREAM)
  → torso-local shoulder / elbow / wrist geometry
  → One Euro smoothing
  ┌─ RL path ──────────────────────────────────────────┐
  │  24-D target obs (direction vectors + arm plane)   │
  │  → PPO policy forward pass (PyTorch, no ROS2)      │
  │  → Isaac Sim joint position targets                │
  └────────────────────────────────────────────────────┘
  ┌─ IK path ──────────────────────────────────────────┐
  │  PoseTarget (6-DOF end-effector)                   │
  │  → C++/Eigen pose-likeness IK (SciPy fallback)     │
  │  → /left|right_forward_position_controller/commands│
  │  → Gazebo / real hardware                          │
  └────────────────────────────────────────────────────┘
```

---

## Setup

### Common dependencies

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

mkdir -p models
curl -s -o models/pose_landmarker_heavy.task \
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
```

### Isaac Lab (RL path)

Install [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) into a separate venv
(`~/isaac_venv`). The RL environment requires Isaac Sim 4.5 + Isaac Lab 2.x.

Convert the URDF to USD once (only needed after URDF changes):

```bash
source /opt/ros/humble/setup.bash
source install/local_setup.bash
source ~/isaac_venv/bin/activate
python3 scripts/convert_urdf_local.py \
  --urdf gazebo_openarm/urdf/openarm_dual_arm_gazebo.urdf.xacro \
  --output rl/assets/openarm_bimanual.usd
```

### ROS2 + Gazebo (IK / hardware path)

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --parallel-workers 1 --executor sequential
source install/setup.bash
```

---

## RL Training

Extract target poses from a reference video (one-time):

```bash
source venv/bin/activate
python3 scripts/prepare_rl_poses.py --input videos/sample.mp4
```

Train (≈1.5 h on RTX 5060 Ti, 64 parallel envs):

```bash
source ~/isaac_venv/bin/activate
python3 train_retarget.py --num_envs 64 --headless
```

Checkpoints are saved under `logs/skrl/openarm_retarget/*/checkpoints/`.
`best_agent.pt` tracks the highest mean episode reward.

**Known issue (first run):** `entropy_loss_scale: 0.005` causes policy STD to
drift to ~7 after step 200k, limiting final quality. For the next run set:

```yaml
# rl/agents/skrl_ppo_cfg.yaml
entropy_loss_scale: 0.0
max_log_std: 0.5
```

---

## RL Demo (Isaac Sim)

```bash
source ~/isaac_venv/bin/activate
python3 demo_isaac_gui.py                              # default: slow-motion sample video
python3 demo_isaac_gui.py --source videos/sample.mp4  # full-speed video
python3 demo_isaac_gui.py --source 0                   # webcam
python3 demo_isaac_gui.py --checkpoint path/to/agent.pt
```

Two Isaac Sim windows open: the main 3D viewport (robot) and a floating
"Reference Video" panel showing the source video with skeleton overlay.

---

## IK / Gazebo Demo

Terminal 1 — launch Gazebo:

```bash
source /opt/ros/humble/setup.bash && source install/setup.bash
ros2 launch pose2arm openarm_gazebo.launch.py gui:=true
```

Terminal 2 — run retargeting:

```bash
source venv/bin/activate
source /opt/ros/humble/setup.bash && source install/setup.bash
python3 scripts/view_pose_and_frame.py --input videos/sample.mp4 --profile
```

Useful flags: `--headless --max-frames N`, `--delegate cpu`, `--no-gazebo`,
`--profile`.

---

## Coordinate Convention

`retarget.compute_body_frame()` defines the human torso frame:

- `+body_x`: left shoulder → right shoulder
- `+body_y`: hip midpoint → shoulder midpoint
- `+body_z`: torso normal from `cross(body_x, body_y)`

Body → robot mapping (same for both arms, reflection is in URDF geometry):

```python
OPENARM_BODY_TO_ROBOT = [[ 0, 0, -1], [-1, 0, 0], [0, 1, 0]]
```

Human forward → robot `+X`, human right → robot `-Y`, human up → robot `+Z`.

---

## OpenArm Model

`gazebo_openarm/urdf/openarm_dual_arm_gazebo.urdf.xacro`:

- OpenArm v2.0 joint origins, axes, limits, velocities, inertials and meshes.
- Bimanual base spacing: left `y = +0.031 m`, right `y = −0.031 m`.
- Positive collision mesh scales (DART rejects negative scales from upstream).
- Simplified torso/head for display; no gripper.

---

## Smoke Tests

```bash
source venv/bin/activate
python3 -m py_compile extract_pose.py ik_solver.py openarm_common.py \
        openarm_live.py pose_constants.py retarget.py smoothing.py scripts/*.py
python3 smoothing.py
python3 scripts/smoke_test_retarget_geometry.py
python3 scripts/smoke_test_openarm_ik.py

# ROS2 model check (needs ROS2 sourced)
source /opt/ros/humble/setup.bash && source install/setup.bash
python3 scripts/smoke_test_openarm_model.py
```

---

## Current Limitations

- RL policy trained on `sample.mp4` only; generalisation to other motions or
  body proportions is untested.
- Policy STD explosion in first training run causes visible jitter in demo
  (mitigated by EMA smoothing, fixed by retraining with `entropy_loss_scale: 0`).
- IK-path coupled collision avoidance (dual-arm `least_squares`) is Python/SciPy
  and can create occasional latency spikes; no equivalent in the RL path (the
  policy has no explicit collision cost).
- MediaPipe `pose_world` landmarks assume GHUM body proportions; camera-time
  accuracy on real subjects is untested.

---

## Performance Notes

Timing results for the IK forwarder and dual-arm optimisations are in
`docs/performance_notes.md`.
