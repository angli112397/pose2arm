# pose2arm

Real-time video demo for mapping MediaPipe human arm landmarks onto a
simplified dual OpenArm v2.0 model in ROS2 Humble + Gazebo Ignition/gz.

```text
video frame
  -> MediaPipe PoseLandmarker LIVE_STREAM mode, GPU by default
  -> live pose_world skeleton overlay using the latest completed result
  -> torso-local shoulder/elbow/wrist geometry
  -> One Euro smoothing
  -> C++/Eigen pose-likeness OpenArm IK, SciPy fallback
  -> /left_forward_position_controller/commands
  -> /right_forward_position_controller/commands
  -> Gazebo dual-arm display model
```

The project direction is live retargeting. Precomputed `.npz` files are kept
only for debugging and smoke tests, not for the presentation path.

## Retargeting Baseline

The current baseline optimizes robot posture similarity instead of hand-only
endpoint error:

```text
minimize over q:
  upper-arm direction error
+ forearm direction error
+ wrist semantic direction error
+ arm-plane direction error
+ clipped elbow-angle error
+ temporal smoothness
+ home-pose and soft joint-limit penalties
```

The elbow target is clipped before the optimizer sees it because the simplified
OpenArm chain cannot physically represent a fully straight human elbow without
running near a joint-limit/singularity branch.

## Coordinate Convention

`retarget.compute_body_frame()` defines the human torso frame:

- `+body_x`: left shoulder to right shoulder
- `+body_y`: hip midpoint to shoulder midpoint
- `+body_z`: torso normal from `cross(body_x, body_y)`

The Gazebo display frame is:

- `+robot_x`: robot front/face
- `-robot_y`: robot right side
- `+robot_y`: robot left side
- `+robot_z`: up

The body-to-robot map is fixed for both arms:

```python
OPENARM_BODY_TO_ROBOT = [
    [ 0, 0, -1],
    [-1, 0,  0],
    [ 0, 1,  0],
]
```

So human forward maps to robot `+X`, human right maps to robot `-Y`, human left
maps to robot `+Y`, and up maps to robot `+Z`. Do not add an extra left-arm
flip in retargeting; the OpenArm left arm is already reflected in URDF joint
geometry.

## OpenArm Model

`gazebo_openarm/urdf/openarm_dual_arm_gazebo.urdf.xacro` keeps:

- OpenArm v2.0 left/right arm joint origins, axes, limits, velocities, inertials,
  and arm meshes.
- Official bimanual base mount spacing: left `y=+0.031 m`, right `y=-0.031 m`.
- Left arm visual reflection matching the upstream preset.
- Positive collision mesh scales for Gazebo/DART compatibility; upstream
  reflected collision scales are intentionally not copied because DART rejects
  negative collision mesh scale.
- Simplified torso/head display geometry and no gripper/hand.

`scripts/smoke_test_openarm_model.py` expands the xacro and checks the joint
geometry against the local upstream OpenArm description when available.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

mkdir -p models
curl -s -o models/pose_landmarker_heavy.task \
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
```

Build with one worker:

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --parallel-workers 1 --executor sequential
source install/setup.bash
```

## Run

Terminal 1:

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch pose2arm openarm_gazebo.launch.py gui:=true
```

The default Gazebo world uses a recording-friendly GUI layout: only the 3D
view is loaded, without the entity tree or component-inspector sidebars.

Terminal 2:

```bash
source venv/bin/activate
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run pose2arm view_pose_and_frame.py \
  --input videos/sample.mp4 \
  --profile
```

The demo is intentionally narrow now: async MediaPipe, dual arms, video-clock
playback, and Gazebo publishing are the default path. Useful remaining flags:

- `--headless --max-frames N`: run a bounded smoke demo without opening the video window.
- `--delegate cpu`: force CPU MediaPipe. The default `gpu` delegate falls back
  to CPU automatically if EGL/GPU setup is unavailable in a headless shell.
- `--no-gazebo`: show only the MediaPipe overlay, without publishing arm commands.
- `--profile`: print IK forwarder timing stats.

## Smoke Tests

```bash
source venv/bin/activate
python3 -m py_compile extract_pose.py ik_solver.py openarm_common.py openarm_live.py pose_constants.py retarget.py smoothing.py scripts/*.py
python3 smoothing.py
python3 scripts/smoke_test_retarget_geometry.py
python3 scripts/smoke_test_openarm_ik.py

source /opt/ros/humble/setup.bash
source install/setup.bash
python3 scripts/smoke_test_openarm_model.py
colcon build --symlink-install --parallel-workers 1 --executor sequential
```

## Current Limits

- The baseline is not SEW-Mimic's full closed-form solver; it is a numerical
  pose-likeness IK matched to the current OpenArm display model.
- The ordinary independent IK path is backed by a C++/Eigen extension. The
  coupled collision fallback is still Python/SciPy and can create occasional
  latency spikes.
- MediaPipe pose_world landmarks are good enough for the current demo, but the
  project still needs camera-time tests after moving from video files to live
  camera input.
- The simplified Gazebo torso is only a presentation body; the arm kinematics
  are the part intentionally matched to OpenArm v2.0.

## Performance Notes

Timing results for the async GPU demo, IK forwarder, and dual-arm IK
optimizations are recorded in `docs/performance_notes.md`.
