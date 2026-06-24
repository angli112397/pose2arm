# Known limitations and failure modes

Status: items 1, 2, 4, 5, 6, 7, 8, and 9 are confirmed on real footage or by
implementation/testing. Item 3 is expected from the geometry but hasn't
been triggered on real footage yet.

## 1. ikpy's IK solver has a singular all-zero seed (confirmed)

All-zero is a stationary point for this Panda chain's SLSQP-based solver:
asking `chain.inverse_kinematics` to start from the all-zero initial
position returns the input unchanged instead of converging, with no error
raised. Fix: `ik_solver.PandaIK` always warm-starts from either the previous
frame's solution or a fixed bent-elbow `HOME_SEED`, never from zero.

## 2. Smoothing before vs. after IK trades off tracking error against jerk (confirmed)

Two architecturally different places to smooth, both implemented
(`retarget.py --smoothing-stage {keypoints,joint_angles}`):

- **Before IK** (smoothing the body-frame keypoints): IK closes the loop on
  whatever target it's given, so `ee_positions` tracks `target_positions`
  almost exactly regardless of how aggressively the keypoints were smoothed
  -- tracking RMSE stays ~0 by construction. All the smoothing cost shows up
  as the robot lagging the *true* human motion, not as a position error
  against its own (already-smoothed) target.
- **After IK** (smoothing the solved joint angles directly): the smoothed
  angles no longer correspond to the per-frame IK target, so a real,
  measurable tracking error appears. On a synthetic dry run (see below) this
  was ~8cm RMSE for a comparable amount of jerk reduction.

Neither is "wrong" -- pre-IK smoothing is the more honest signal-processing
choice (smooth the noisy sensor reading, then solve exactly), post-IK
smoothing is what you'd reach for if IK itself were jittery rather than the
input. Default is pre-IK (`--smoothing-stage keypoints`).

Caveat found on real footage: tracking RMSE is only ~0 "by construction" when
every target is comfortably reachable. On the real clip below, some raw
(unsmoothed) targets push near `panda_joint2`'s 1.83 rad limit and IK
converges to a worse local solution there, so pre-IK smoothing *also*
reduced tracking RMSE in practice (6.3cm -> 2.0cm) instead of leaving it at
exactly zero -- smoother inputs are also more consistently reachable inputs.

## 3. Straight-arm orientation singularity (expected, not yet triggered on real footage)

`retarget.compute_arm_frame` builds the target orientation from
`upper_arm x forearm`. When the arm is fully extended, that cross product
vanishes and the arm-plane normal is undefined. Handled by reusing the
previous frame's normal (`prev_normal`) -- but the very first frame of a
video, if it happens to start on a fully straight arm, has no previous
frame to fall back on and will raise. Mitigation if this happens: have the
demo video start from a visibly bent elbow.

## 4. Monocular depth is still inferred, not measured (refined, not fully fixed)

Originally: the normalized landmarks' z is an unscaled relative-depth
estimate, not a real distance. Refined after switching to
`pose_world_landmarks` (see #7): depth is now in real meters with an
anatomically-plausible (GHUM-trained) prior, a real improvement, not just a
unit change -- but it's still a monocular estimate. A single camera can't
directly measure distance, so the network infers a *plausible* metric pose
from 2D cues + the learned prior rather than measuring one. The arm moving
directly toward/away from the camera is still expected to be the least
reliable axis of motion in this pipeline, just less unreliable than before.

## 5. Low-confidence frames use "hold last good value" (confirmed, simplified by design)

`retarget._fill_holds` reuses the most recent frame where MediaPipe reported
a detection at all (`pose_present`), rather than per-landmark visibility
scores or interpolation. This is the simplification the project plan
explicitly chose over a more robust scheme (e.g. per-joint visibility
thresholds with interpolation across short gaps) to keep scope small. A
real occlusion-heavy clip would likely show visible "freezing" of the arm
during the held frames -- expected, not a bug.

## 6. ikpy's end-effector frame is `panda_leftfinger`, not the hand center (confirmed, by design)

`panda_hand`'s URDF has three children (left finger, right finger,
grasp-target); ikpy's URDF walker resolves the branch by picking the first
one it encounters. Rather than fight that with a hand-written
joint/link-alternating `base_elements` path, both `ik_solver.py` and
`sim_arm.EE_LINK_INDEX` deliberately use the same `panda_leftfinger` frame
(fingers pinned at 0), which is what made the Day-4 ikpy/PyBullet
cross-validation match to ~1e-8 m instead of off by the finger's fixed
offset from hand-center. The few-cm offset from the anatomical hand center
is immaterial for this demo.

## 7. Body-frame axes amplify ordinary detector jitter into large rotation swings (confirmed on real footage, fixed at the source)

`compute_body_frame`'s x/y axes come from *differences* of nearby joints
(shoulder-to-shoulder, hip-center-to-shoulder-center) -- short baselines
relative to per-joint detector noise. A few pixels of noise on each shoulder
point is a small fraction of the person's height, but it's a much bigger
fraction of the *shoulder-width* baseline used to derive the x-axis, so it
turns into a large angular swing of the derived frame.

Three things were tried, in order, on a real 5s/60fps clip
(`videos/sample.mp4`), measured with `frame_angular_jitter_deg` (RMS
frame-to-frame rotation of the derived body frame):

1. **Heavy temporal filtering** of the 4 root joints (One Euro Filter,
   `min_cutoff=0.4`) before computing axes, on the prior that torso
   orientation changes slowly. Worked (15.47 -> 1.37 deg/frame) but at the
   cost of real lag, and treats the symptom (noisy input) rather than asking
   why the input was that noisy.
2. **Kabsch/Procrustes rigid-template fitting**: calibrate a fixed torso
   shape from the first frames, rigidly register it against every frame
   (the same algorithm OpenSim's "scaling" step and other motion-capture
   pipelines use). Mathematically validated (recovers a known
   rotation+translation to ~1e-16) but only gave a consistent ~10% extra
   reduction on top of whatever temporal filtering was already applied, at
   every cutoff tested -- the template itself is built from the same noisy
   video, so it isn't actually injecting independent information, just more
   temporal averaging done once instead of continuously. Not the fix.
3. **The actual fix: use `pose_world_landmarks` instead of `pose_landmarks`.**
   MediaPipe's Tasks API returns *two* outputs per frame: normalized
   image-space landmarks, and separate real-world-metric "world landmarks"
   (meters, origin at the hip midpoint). BlazePose's world-landmark head was
   trained by fitting Google's GHUM statistical body model to 2D annotations
   -- i.e. it carries a population-level anatomical-proportion prior, baked
   into the network weights, that the normalized-landmark output doesn't
   have. Switching the *input* this geometry is computed from, with zero
   additional filtering, dropped jitter from 15.49 to 2.95 deg/frame (81%) --
   for free, same forward pass, no added latency. Switching the pose model
   from `pose_landmarker_lite` to `pose_landmarker_heavy` (irrelevant
   inference-speed cost here, since video is processed offline, not live)
   brought it to 2.13. A light residual One Euro Filter
   (`min_cutoff=2.0`, 5x more responsive than step 1's filter) on top of that
   gets to ~1.0-1.1 deg/frame -- better stability than step 1's heavily-lagged
   result, with far less lag.

Approach 3 (`pose_world` + `pose_landmarker_heavy`) is what's implemented.
Two more things were tried after it and also dropped, for a different
reason each -- both are worth knowing about, not worth carrying as code:

4. **Tuning `min_cutoff` with `beta` left at 0.** The first `pose_world`
   version reused `min_cutoff=2.0, beta=0` from an earlier cutoff-only sweep
   -- with `beta=0` the One Euro Filter's adaptive term (`cutoff = min_cutoff
   + beta*|velocity|`) never engages, so it was really just a fixed low-pass
   filter the whole time, not actually using what distinguishes One Euro
   from a plain EMA. Measuring *only* rest-jitter (as that sweep did) is
   blind to this: it can't tell "stable because well-tuned" from "stable
   because it's smoothing through everything, including real fast motion."
   Re-tuning with the full two-step method (Casiez et al. 2012: min_cutoff
   for rest-jitter, then beta for fast-motion lag, checking both, not just
   jitter) on a real clip with a genuine 4.5 m/s torso movement found
   `min_cutoff=0.3, beta=3.0` gave ~12% better rest-jitter than `2.0/0`for
   only ~4% worse lag during that fast movement -- beta properly engaged
   instead of switched off bought real headroom.
5. **Calibrating `min_cutoff` per-video** (binary-search it from each
   video's own first ~30 frames, mirroring `Retargeter.calibrate`'s
   calibrate-once pattern). This assumes a short prefix is representative
   of how much smoothing the whole clip needs. Tested on two different real
   clips (one with continuous full-body motion, one a dance video with a
   held intro then energetic jumps/spins): the calibrated value swung by
   more than 10x depending on exactly how many frames were included --
   0.051 to 5.0 (the search bracket's own bounds) on one clip; bimodal
   (boundary-to-boundary) on the other. Root cause: `Retargeter.calibrate`
   and the GUI's `ScaleCalibrator` calibrate genuinely time-invariant body
   properties (arm length, shoulder width) where any window gives roughly
   the same answer. "How much should this clip be smoothed" is not
   time-invariant -- it depends on what the person is doing in whichever
   window you happen to sample, and real clips mix calm and dynamic
   segments. Confirmed this isn't solvable by picking a smarter window
   either: MediaPipe's own legacy smoothing calculator
   (`RelativeVelocityFilter`, used by the old Solutions API's
   `smooth_landmarks=True`) uses fixed constants (`window_size=5`,
   `velocity_scale=10.0`) and relies entirely on its own frame-by-frame
   velocity term -- which needs no calibration, since it reacts to the
   immediately preceding sample, not a separate baseline phase -- to handle
   within-clip motion changes. Biomechanics (Winter-style residual analysis)
   and speech enhancement (Martin 2001 minimum-statistics noise tracking)
   have their own established techniques for this same class of problem,
   each with its own documented caveats; none of them work by calibrating a
   single number from an assumed-representative prefix. Settled on fixed
   constants (`ROOT_MIN_CUTOFF = 0.3`, `ROOT_BETA = 3.0`), cross-checked
   against representative calm/fast segments from two different real clips
   instead of calibrated against either.

Worth noting separately: the Tasks API (what this project uses) does not
ship `RelativeVelocityFilter` or any equivalent at all -- confirmed by
multiple people inspecting `pose_landmarker_graph.cc` directly in
[google-ai-edge/mediapipe#4507](https://github.com/google/mediapipe/issues/4507),
an open issue (30+ comments, 2023 to present) about exactly this gap
relative to the legacy Solutions API. Several commenters' own attempts to
patch it with a hand-written One Euro Filter on the *normalized* landmarks
reported no real improvement -- consistent with this project's own finding
that the bigger lever is which MediaPipe output you filter
(`pose_world_landmarks`), not the filter itself.

## 8. Bone-length renormalization (shoulder-elbow-wrist) tested, no benefit (confirmed negative result)

Unlike the torso, the arm articulates -- can't apply a rigid Kabsch fit to
it -- but upper-arm and forearm length are still real anatomical constants
that the per-frame elbow/wrist filtering doesn't use at all. Measured how
much that constraint is actually being violated by noise: upper-arm length
CV (std/mean) was 10.1%, forearm 15.1%, on a real clip -- a bone's true
length cannot change frame to frame, so unlike angular jitter (which
conflates real motion with noise), 100% of this variation is noise. Tried
the cheap fix: renormalize the observed elbow/wrist to the calibrated
(median) bone length, keeping the observed *direction*, forcing the
*magnitude*. Result: slightly worse, not better -- wrist frame-to-frame RMS
displacement 0.0760m -> 0.0801m unfiltered, 0.0514m -> 0.0524m combined with
the temporal filter. Root cause: this renormalization only corrects the
radial (along-bone) component of the error; real per-joint 3D detection
noise is closer to isotropic, so the dominant (angular) component is left
completely untouched, and discarding the radial degree of freedom can
remove a component that was incidentally partially canceling angular error
in the tip position, not introducing one. A proper constrained fit (true
weighted IK over the 2-link chain, not just renormalization) might do
better, but given Kabsch's own ~10% ceiling on the torso (a stronger, more
constrained 4-point rigid body, item 7), a 3-point articulated chain seems
unlikely to do dramatically better -- not implemented.

## 9. Arm keypoint smoothing: jerk-reduction and lag-reduction pull in opposite directions for this signal (confirmed, resolved by picking a side deliberately)

The root filter's two objectives (rest-jitter, fast-motion lag) pointed the
same direction, so Casiez's two-step method converged to one sensible
operating point. The arm/wrist signal doesn't have that luxury: jerk is a
3rd derivative, hypersensitive to *any* leftover high-frequency content
(real fast motion included), so minimizing jerk wants heavy smoothing
(`beta=0`, low `min_cutoff`) -- the opposite of what minimizing tracking lag
wants. On a real clip's wrist trajectory:

| `min_cutoff` | `beta` | jerk reduction | fast-motion lag error |
|---|---|---|---|
| 0.3 | 0.0 | 95.6% (best) | 0.2138 m (worst) |
| 1.0 | 0.0 (the untuned default before this) | 86.5% | 0.1560 m |
| 8.0 | 10.0 | 27.4% (worst) | 0.0292 m (best) |

`ARM_BETA = 0.0` looks like the same oversight as the root filter's original
`ROOT_BETA = 0.0` (see item 7), but it isn't -- that one was an unexamined
default; this one is what minimizing jerk requires, chosen deliberately
after seeing that *any* `beta > 0` trades jerk away for lag on this signal.
Settled on `ARM_MIN_CUTOFF = 0.3, ARM_BETA = 0.0` (jerk-favoring end): the
deliverable is what the robot arm looks like, not a faithful reproduction of
the performer's exact motion, so smooth-but-slightly-simplified robot motion
is the right tradeoff for this project, not high-fidelity-but-jerky tracking.
Smoothing also changed from opt-in to on-by-default accordingly (CLI is now
`--no-smoothing` to disable it, not a choice of algorithm -- `ema`/`savgol`
were dropped from `smoothing.py` entirely once One Euro Filter was the only
one ever actually recommended) -- every measurement in this file and
`README.md`'s reproduce section showed a clear, one-sided benefit (~95%
jerk reduction for an acceptable lag cost), so there was no real reason left
to make this opt-in.

## Real-footage results

Measured on a real clip (697 frames, ~29s, pose detected on 100% of them),
reading `pose_world` with `pose_landmarker_heavy`, default
`--smoothing-stage keypoints`, `ROOT_MIN_CUTOFF=0.3`/`ROOT_BETA=3.0`,
`ARM_MIN_CUTOFF=0.3`/`ARM_BETA=0.0`:

| metric | no smoothing | one_euro |
|---|---|---|
| body-frame RMS jitter (deg/frame) | 1.83 | 1.83 |
| tracking RMSE (m) | 0.0262 | 0.0000 |
| jerk RMS (rad/s^3) | 17314.5 | 916.5 |
| jerk reduction | -- | 94.7% |
| IK jump count (>0.2 rad) | 284 | 23 |

(Body-frame jitter is identical between columns by design -- that's the
root filter, which is always on regardless of `--no-smoothing`, not
affected by the arm-smoothing setting being compared here.)
