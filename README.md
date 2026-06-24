# pose2arm

Video of a human arm -> MediaPipe pose keypoints -> geometric retargeting ->
IK -> a Franka Panda arm moving the same way, in PyBullet. Built as a
companion to [tarantula](https://github.com/angli112397/tarantula) (RL/control-
focused) to cover the vision-integration side of the same portfolio.

```text
video file (recorded, not live camera)
  -> MediaPipe PoseLandmarker (heavy), VIDEO running mode (extract_pose.py)
     -- reads pose_world_landmarks (metric, GHUM-trained), not normalized pose_landmarks
  -> torso-local body frame + shoulder/elbow/wrist geometry (retarget.py)
  -> One Euro Filter smoothing (smoothing.py)
  -> ikpy inverse kinematics for a Franka Panda chain (ik_solver.py)
  -> PyBullet headless rendering (sim_arm.py)
  -> quantified raw-vs-smoothed comparison (evaluate.py)
```

## Status

Tested end to end on real clips (currently `videos/sample.mp4`, ~29s,
1280x720@24fps): MediaPipe detected a pose on 100% of frames. The body-frame
construction had a real, large problem on real footage -- see
`FAILURE_MODES.md` #7 -- traced to using the wrong MediaPipe output
(normalized landmarks instead of the metric, GHUM-trained world landmarks)
and fixed at the source, not papered over with extra filtering. Same section
also covers why the residual smoothing filter's parameters are fixed
constants rather than calibrated per-video (tried, found unstable across two
different real clips, root-caused, dropped). Synthetic keypoints
(`scripts/make_synthetic_keypoints.py`) remain useful for fast iteration
without re-running MediaPipe, but real footage is what actually validates
this pipeline.

```bash
source venv/bin/activate
python3 extract_pose.py --input videos/<your_clip>.mp4 --output data/keypoints.npz \
    --overlay-video out/overlay_check.mp4
python3 scripts/view_pose_and_frame.py --input videos/<your_clip>.mp4  # live GUI check
```

## Setup

```bash
python3 -m venv venv  # or: pip install --user virtualenv && python3 -m virtualenv venv
source venv/bin/activate
pip install -r requirements.txt

mkdir -p models
curl -s -o models/pose_landmarker_heavy.task \
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
curl -s -o models/hand_landmarker.task \
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
```

`heavy`, not `lite`: this project processes pre-recorded video offline, so
the ~3x slower inference doesn't matter, and it measurably reduces jitter
(see `FAILURE_MODES.md` #7).

## Reproduce (full chain)

```bash
source venv/bin/activate

python3 extract_pose.py --input videos/raw_demo.mp4 --output data/keypoints.npz \
    --overlay-video out/overlay_check.mp4

python3 retarget.py --keypoints data/keypoints.npz --no-smoothing \
    --output data/joint_angles_raw.npz
python3 retarget.py --keypoints data/keypoints.npz \
    --output data/joint_angles_smoothed.npz

python3 sim_arm.py --joint-angles data/joint_angles_raw.npz --output out/demo_raw.mp4
python3 sim_arm.py --joint-angles data/joint_angles_smoothed.npz --output out/demo_smoothed.mp4

python3 evaluate.py --raw data/joint_angles_raw.npz --smoothed data/joint_angles_smoothed.npz \
    --output-csv out/metrics.csv --output-fig out/jerk_comparison.png
```

Arm smoothing is on by default (pass `--no-smoothing` to compare against
raw, as the reproduce commands above do) -- ~95% jerk reduction for an
acceptable lag cost, on every clip tested, left no real reason to keep it
opt-in. There's only one smoothing algorithm in this project (One Euro
Filter); `--no-smoothing` is a toggle, not a choice between algorithms.
`--smoothing-stage {keypoints,joint_angles}` (default `keypoints`) is still
a real choice -- see `FAILURE_MODES.md` #2 for why it changes what the
tracking-error number even means. Torso-frame stabilization (reading
`pose_world` + a light residual filter) is not a flag at all -- it's just
how `run_pipeline` works; see `FAILURE_MODES.md` #7 for what else was tried
there, and #9 for why the arm filter ended up with different constants
(`ARM_MIN_CUTOFF`/`ARM_BETA`) than the root filter despite using the same
underlying One Euro Filter code.

## Smoke tests (no video required)

```bash
source venv/bin/activate
python3 scripts/smoke_test_retarget_geometry.py
python3 smoothing.py
python3 scripts/smoke_test_sim_ik.py
python3 scripts/make_synthetic_keypoints.py  # then re-run the "Reproduce" commands above on it
```

## Design notes

- **Use `pose_world_landmarks`, not `pose_landmarks`, for any geometry**:
  MediaPipe's Tasks API returns both per frame. World landmarks are metric
  (meters, hip-centered) and BlazePose's world-landmark head was trained by
  fitting Google's GHUM statistical body model to 2D annotations -- a
  population-level anatomical prior the normalized output doesn't have.
  Switching to it cut body-frame jitter 81% with zero added latency, before
  any filtering of our own. Two heavier fixes (aggressive temporal
  filtering, Kabsch/Procrustes rigid-template fitting) were tried first and
  are documented but removed from the code once this was found -- see
  `FAILURE_MODES.md` #7.
- **Retargeting is geometric, not coordinate-copy**: the IK target orientation
  comes from the shoulder/elbow/wrist vectors via cross product + Gram-Schmidt
  (`retarget.compute_arm_frame`), not from pasting the wrist position straight
  onto the end effector. Elbow flexion angle is computed and reported as a
  diagnostic but does not drive a robot joint directly -- a 7-DOF arm's elbow
  configuration is resolved by IK's nullspace, not pinned from 3 keypoints.
- **Kinematic visualization, not a controller**: `sim_arm.py` uses
  `resetJointState` (instant pose set), not motor/torque control. Right
  tradeoff for "does the retargeted motion look correct"; would need a real
  controller before driving hardware.
- **ikpy and PyBullet are cross-validated** to agree on forward kinematics
  for the Panda chain to ~1e-8 m (`scripts/smoke_test_sim_ik.py`) by using the
  same end-effector frame (`panda_leftfinger`, fingers pinned at 0) on both
  sides -- see `FAILURE_MODES.md` #6.
- **No ROS2/MoveIt2 here on purpose**: tarantula already demonstrates that
  stack; this project deliberately uses a different, lighter one (PyBullet +
  ikpy, pure Python) for both faster iteration and portfolio breadth.

See `FAILURE_MODES.md` for the specific failure modes found (and one real
bug caught: ikpy's IK solver silently fails to converge from an all-zero
seed).
