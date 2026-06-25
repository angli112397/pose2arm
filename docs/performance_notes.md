# Performance Notes

Date: 2026-06-25

These measurements were collected on the local demo machine using:

- GPU: NVIDIA GeForce RTX 5060 Ti, driver 580.159.03, 16 GB VRAM
- ROS: Humble
- Simulator: Gazebo Ignition/gz with `gz_ros2_control`
- Controller manager update rate: 100 Hz
- Demo input: `videos/sample.mp4`
- Demo mode: default async dual-arm Gazebo publishing with `--delegate gpu --profile`

Build command:

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --parallel-workers 1 --executor sequential
```

## Metric Meanings

- `submitted`: latest pose results submitted to the IK forwarder.
- `processed`: pose results actually processed by IK.
- `dropped`: stale pose results overwritten by the latest-only mailbox while IK was busy.
- `age`: time from pose submission to IK processing start.
- `solve`: IK solve plus joint command publish time.
- `period`: time between consecutive joint command publishes.
- `ind`: frames solved by independent left/right IK.
- `coupled`: frames that fell back to coupled 14-DoF collision-aware IK.

## Controller Rate

The active controller manager reports:

```text
/controller_manager update_rate = 100 Hz
```

The forward position controllers therefore sample commands every 10 ms, but
the command update rate is limited by how often the IK forwarder publishes new
joint commands.

## Async Pipeline Sanity Check

Full-video async run before IK optimization:

```text
MediaPipe completed: 688 / 697 submitted frames
pending_dropped: 2
displayed with latest pose: 687 / 697 frames
```

IK forwarder:

```text
submitted=687
processed=230
dropped=457
age mean/p95/max = 21.4 / 43.0 / 87.4 ms
solve mean/p95/max = 123.1 / 170.1 / 301.6 ms
period mean/p95/max = 125.8 / 171.0 / 302.7 ms
```

Conclusion: MediaPipe/GPU and GUI display were keeping up. The dominant
latency source was the coupled dual-arm IK solve, which limited Gazebo command
updates to about 8 Hz.

## Optimization History

### Baseline Coupled Dual-Arm IK

Every frame used one 14-DoF `scipy.optimize.least_squares` solve with collision
residuals.

Full-video profile:

```text
solve mean/p95/max = 123.1 / 170.1 / 301.6 ms
period mean/p95/max = 125.8 / 171.0 / 302.7 ms
```

### Independent IK With Coupled Fallback

Change:

- Solve left and right arms independently first.
- Check inter-arm capsule distance.
- Only run the 14-DoF coupled solve when the independent solution is near the
  collision threshold.

Short profile:

```text
solve mean/p95/max = 32.1 / 76.6 / 187.7 ms
period mean/p95/max = 47.0 / 82.9 / 188.2 ms
ind=64
coupled=5
```

Improvement: command update rate rose from about 8 Hz to about 21 Hz on the
short profile.

### Reduced Coupled Fallback Cost

Change:

- `DUAL_ARM_FALLBACK_DISTANCE = 0.060 m`
- `DUAL_ARM_COUPLED_MAX_NFEV = 20`
- Coupled solve tolerances relaxed to `1e-4`

Short profile:

```text
solve mean/p95/max = 31.7 / 83.1 / 117.0 ms
period mean/p95/max = 46.2 / 95.1 / 117.3 ms
```

Improvement: reduced worst-case spikes from roughly 188 ms to roughly 117 ms
on the short profile.

### Consecutive-Frame Fallback Gate

Change:

- `DUAL_ARM_FALLBACK_DISTANCE = 0.055 m`
- `DUAL_ARM_FALLBACK_CONSECUTIVE_FRAMES = 2`
- Coupled solve still limited to `max_nfev=20`

Short profile:

```text
solve mean/p95/max = 30.0 / 60.5 / 123.4 ms
period mean/p95/max = 45.3 / 79.6 / 124.3 ms
ind=67
coupled=4
```

GUI profile during the same configuration:

```text
solve mean ~= 43 ms
period mean ~= 48 ms
coupled fallback triggered less often than earlier versions
```

Interpretation: the pipeline is now usually limited by independent 7-DoF IK,
with occasional coupled fallback spikes. Remaining latency should be addressed
by reducing fallback frequency further, replacing fallback with a cheaper
avoidance heuristic, or moving to resolved-rate/QP IK.

### Threaded Independent IK Experiment

Experiment:

- Tried a persistent `ThreadPoolExecutor(max_workers=2)` to solve left and
  right independent IK in parallel.
- Kept coupled fallback single-threaded.

Short profile with threads:

```text
solve mean/p95/max = 35.9 / 65.1 / 165.2 ms
period mean/p95/max = 46.2 / 90.7 / 165.5 ms
ind=67
coupled=4
```

The threaded version was worse than the serial independent solve, likely due
to Python scheduling/GIL overhead and residual/FK work still being partly
Python-side. The experiment was reverted.

Post-revert confirmation:

```text
solve mean/p95/max = 29.7 / 58.5 / 138.2 ms
period mean/p95/max = 45.5 / 81.4 / 138.5 ms
ind=67
coupled=4
```

### Collision Gate And Wrist Anchor Review Fixes

Change:

- Split collision fallback into two bands:
  - `distance < DUAL_ARM_SAFE_DISTANCE` triggers coupled fallback immediately.
  - `DUAL_ARM_SAFE_DISTANCE <= distance < DUAL_ARM_WARNING_DISTANCE` requires
    consecutive near frames before fallback.
- Added a low-weight `wrist_position` residual to pose-likeness IK so posture
  matching remains primary while the robot wrist/tool has a weak positional
  anchor.

Short profile:

```text
solve mean/p95/max = 30.8 / 67.3 / 123.9 ms
period mean/p95/max = 46.0 / 96.7 / 124.2 ms
ind=63
coupled=4
```

The added wrist anchor did not materially change runtime in the short profile.

### C++ IK Core Prototype

Change:

- Added `openarm_ik_cpp`, a Python C API extension backed by C++/Eigen.
- Python `OpenArmIK.solve_pose_likeness()` uses the C++ backend by default when
  the extension is available.
- Set `POSE2ARM_DISABLE_CPP_IK=1` to force the old SciPy path for A/B testing.

Short profile with C++ IK:

```text
solve mean/p95/max = 21.6 / 54.6 / 136.7 ms
period mean/p95/max = 44.6 / 79.5 / 137.0 ms
ind=67
coupled=4
```

ROS install-entry smoke profile (`ros2 run`, 20 submitted frames):

```text
solve mean/p95/max = 7.3 / 25.5 / 28.6 ms
period mean/p95/max = 42.6 / 62.4 / 68.6 ms
```

Offline quality check on 50 real pose targets showed the C++ and SciPy solutions
matched closely:

```text
residual_norm cpp mean/p95/max   = 1.268005 / 1.537260 / 1.544845
residual_norm scipy mean/p95/max = 1.267997 / 1.537243 / 1.544826
joint_diff_norm mean/p95/max     = 2.45e-05 / 5.30e-05 / 5.58e-05 rad
```

Interpretation: moving the small-array FK/residual/LM loop out of Python gives
a measurable speedup without materially changing the IK solution on sampled
targets. The remaining long-tail latency is dominated by occasional coupled
fallback frames and command/display synchronization, not by the ordinary
independent IK path.

### C++ IK With Python ThreadPool Experiment

Experiment:

- Released the Python GIL while the C++ extension runs `solve_lm`.
- Re-tried a persistent Python `ThreadPoolExecutor(max_workers=2)` for left and
  right independent IK.

Short profile with threaded left/right calls:

```text
solve mean/p95/max = 28.4 / 48.6 / 162.4 ms
period mean/p95/max = 45.2 / 65.9 / 167.4 ms
ind=67
coupled=3
```

The threaded version was worse than the serial C++ calls on this machine, so
the demo kept the simpler serial independent solve plus latest-only mailbox.

Post-revert short profile:

```text
submitted=75
processed=71
dropped=4
ind=57
coupled=5
age mean/p95/max = 1.9 / 13.7 / 39.3 ms
solve mean/p95/max = 18.1 / 75.8 / 105.1 ms
period mean/p95/max = 45.6 / 77.8 / 105.9 ms
```

## Current Best Command

```bash
source venv/bin/activate
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 run pose2arm view_pose_and_frame.py \
  --input videos/sample.mp4 \
  --profile
```
