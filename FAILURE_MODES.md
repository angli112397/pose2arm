# Failure Modes And Debug Notes

This file keeps notes that apply to the current OpenArm + ROS2/Gazebo live
display chain.

## 1. Use `pose_world`, Not Normalized `pose`, For Geometry

MediaPipe returns both image-normalized landmarks and metric `pose_world`
landmarks. The normalized `pose` array is useful for screen-space drawing,
but retargeting geometry should use `pose_world`.

The current demo projects the `pose_world` skeleton back onto the video for
display, anchored by the normalized shoulder midpoint. This keeps the visual
overlay consistent with the same metric landmarks used by retargeting.

## 2. Body Frame Stabilization Is Needed

Raw camera/world coordinates make torso movement look like arm motion. The
pipeline builds a torso-local frame from shoulders and hips, then expresses
shoulder/elbow/wrist in that frame before retargeting.

The root filter uses fixed One Euro constants:

- `ROOT_MIN_CUTOFF = 0.3`
- `ROOT_BETA = 3.0`

These are deliberately not calibrated per video. A short calibration window
can contain arbitrary motion, so it is not a stable estimate of how much
smoothing a clip needs.

## 3. Arm Smoothing Trades Lag For Appearance

The arm keypoints use the same One Euro implementation but different constants:

- `ARM_MIN_CUTOFF = 0.3`
- `ARM_BETA = 0.0`

This favors smooth robot motion over exact fast-motion timing. For the current
presentation goal, a slightly lagged but stable arm is more useful than a
jittery arm that follows every MediaPipe fluctuation.

## 4. Straight Arms Have An Elbow-Plane Singularity

When upper arm and forearm are nearly collinear, their cross product cannot
define a stable arm plane. `retarget.compute_arm_frame` reuses the previous
valid plane normal in that case. This prevents divide-by-zero behavior, but the
arm can still become visually unstable near a straight-arm branch if the IK
target asks for more extension than the OpenArm linkage can show.

## 5. Human Straight-Arm Targets Need Robot Feasibility Guards

The pose-likeness IK compares upper-arm direction, forearm direction, wrist
direction, arm plane, and elbow angle. A human can visually reach a nearly
180-degree elbow angle, but the simplified OpenArm chain reaches its straight
branch around the joint4 lower limit. Driving the target all the way to the
human elbow angle makes the solver hug a singular/limit boundary.

Current guards:

- clip the target elbow angle before optimization;
- add a soft penalty inside a joint-limit margin;
- warm-start from the previous frame or a bent-elbow home pose.

If the arm appears stuck after a bad command, restart Gazebo. The physics state
can remain wedged even after the publishing node stops.

## 6. OpenArm Display Frame Conventions

The Gazebo display model marks the front of the robot with face/chest markers.
The current frame convention is:

- robot front: `+X`
- robot right: `-Y`
- up: `+Z`

The current body-to-robot mapping is:

```python
OPENARM_BODY_TO_ROBOT = np.array([
    [0.0, 0.0, -1.0],
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
])
```

This was chosen from GUI observation: body upward maps to robot `+Z`, outward
right-arm motion maps to robot `-Y`, and the sample video's forward wrist
motion maps to robot `+X`.
