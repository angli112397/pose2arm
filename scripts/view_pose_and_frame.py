#!/usr/bin/env python3
"""Live GUI sanity check: draws the torso-local coordinate frame axes AND a
skeleton overlay, both from pose_world_landmarks (the metric, GHUM-trained
output retarget.py actually uses for all geometry -- see its module
docstring), on top of the source video, in a real window on this machine's
desktop. Needs a display, not meant to run over a headless SSH session.

pose_landmarks (normalized image-space output) is used only internally, as
a screen-position anchor for projecting the world-landmark skeleton -- it is
never drawn itself, since nothing downstream of extraction ever uses it for
geometry either.

The world skeleton's scale is calibrated in a silent pre-pass before
playback starts (not visibly during the first frames of the demo): multiple
bone pairs (shoulder width, hip width, torso height), each averaged over
several frames, then combined via median -- following the same
multiple-marker-pairs-averaged-over-time practice OpenSim's Scale Tool uses,
rather than a single bone measured once. A single pair measured fresh every
frame would feed that one pair's per-frame noise straight into a
multiplicative scale factor, amplified for any joint far from the anchor
(the wrist most of all). Both sides of every ratio drop the depth
component before comparing (weak perspective throughout) -- mixing a full 3D
world distance against a 2D pixel distance would silently bias the scale
low whenever a calibration frame catches the person at an angle, since the
2D side foreshortens with viewing angle and the 3D side doesn't.

The root filter's min_cutoff/beta (retarget.ROOT_MIN_CUTOFF/ROOT_BETA) are
NOT calibrated the same way -- they're fixed constants. An earlier version
tried calibrating min_cutoff per-video the same way scale is calibrated
above; see retarget.py's module docstring and FAILURE_MODES.md for why
that doesn't work for this particular parameter (scale and bone length are
stable properties of a body, "how much smoothing does this clip need" is
not -- it depends on what the person happens to be doing in whichever
window you calibrate from).

Run: python3 scripts/view_pose_and_frame.py --input videos/<clip>.mp4
     (press q to quit early)
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, REPO_ROOT)

from extract_pose import _make_pose_landmarker, _to_mp_image
from openarm_live import GazeboForwardPositionPublisher, OpenArmLiveController
from pose_constants import LANDMARK, POSE_CONNECTIONS
from retarget import ROOT_BETA, ROOT_MIN_CUTOFF, compute_body_frame
from smoothing import VectorOneEuroFilter

AXIS_COLOR_BGR = {"x": (0, 0, 255), "y": (0, 255, 0), "z": (255, 0, 0)}  # x=red, y=green, z=blue
WINDOW_NAME = "pose2arm: world skeleton + body frame (q to quit)"

# Each calibration "bone" is 1 landmark name (a point) or 2 (their midpoint).
_CALIBRATION_BONES = [
    (("LEFT_SHOULDER",), ("RIGHT_SHOULDER",)),                                   # shoulder width
    (("LEFT_HIP",), ("RIGHT_HIP",)),                                             # hip width
    (("LEFT_SHOULDER", "RIGHT_SHOULDER"), ("LEFT_HIP", "RIGHT_HIP")),            # torso height
]


def _resolve_point(landmarks, names):
    if len(names) == 1:
        return landmarks[LANDMARK[names[0]], :3]
    return (landmarks[LANDMARK[names[0]], :3] + landmarks[LANDMARK[names[1]], :3]) / 2


def _mid(landmarks, name_a, name_b):
    return _resolve_point(landmarks, (name_a, name_b))


class ScaleCalibrator:
    """Calibrates the world-meters -> screen-pixels scale ONCE, before
    playback starts, from multiple bone-pair ratios averaged over multiple
    frames (see module docstring), then holds it fixed for the whole video."""

    def __init__(self, n_calib_frames=10):
        self.n_calib_frames = n_calib_frames
        self._ratios = []
        self._n_frames = 0
        self.scale = None

    @property
    def ready(self):
        # NOT len(self._ratios): add_frame appends len(_CALIBRATION_BONES)
        # ratios per call, so counting ratios instead of frames would lock in
        # the calibration well before n_calib_frames real frames are seen.
        return self._n_frames >= self.n_calib_frames

    @property
    def has_data(self):
        return bool(self._ratios)

    def add_frame(self, world_landmarks, norm_landmarks, width, height):
        self._n_frames += 1
        for names_a, names_b in _CALIBRATION_BONES:
            world_dist = np.linalg.norm(
                _resolve_point(world_landmarks, names_a)[:2] - _resolve_point(world_landmarks, names_b)[:2])
            norm_dist_px = np.linalg.norm(
                (_resolve_point(norm_landmarks, names_a)[:2] - _resolve_point(norm_landmarks, names_b)[:2])
                * [width, height])
            self._ratios.append(norm_dist_px / max(world_dist, 1e-6))

    def finalize(self):
        self.scale = float(np.median(self._ratios))
        return self.scale


def draw_world_skeleton(frame, world_landmarks, norm_landmarks, width, height, scale):
    """Skeleton overlay projected from pose_world_landmarks. Weak-perspective
    projection, anchored at the shoulder midpoint (taken from norm_landmarks,
    the only thing here that's actually in screen-pixel space) and scaled by
    the pre-calibrated world-to-pixel ratio."""
    world_mid_shoulder = _mid(world_landmarks, "LEFT_SHOULDER", "RIGHT_SHOULDER")
    norm_mid_shoulder_px = _mid(norm_landmarks, "LEFT_SHOULDER", "RIGHT_SHOULDER")[:2] * [width, height]

    def project(idx):
        offset = (world_landmarks[idx, :2] - world_mid_shoulder[:2]) * scale
        return (int(norm_mid_shoulder_px[0] + offset[0]), int(norm_mid_shoulder_px[1] + offset[1]))

    pts = {i for pair in POSE_CONNECTIONS for i in pair}
    px = {i: project(i) for i in pts}
    for a, b in POSE_CONNECTIONS:
        cv2.line(frame, px[a], px[b], (255, 255, 0), 2)  # cyan
    for p in px.values():
        cv2.circle(frame, p, 3, (255, 0, 255), -1)  # magenta


def draw_body_frame(frame, world_landmarks, norm_landmarks, width, height, root_filter):
    L_SH, R_SH = world_landmarks[LANDMARK["LEFT_SHOULDER"], :3], world_landmarks[LANDMARK["RIGHT_SHOULDER"], :3]
    L_HIP, R_HIP = world_landmarks[LANDMARK["LEFT_HIP"], :3], world_landmarks[LANDMARK["RIGHT_HIP"], :3]
    L_SH, R_SH, L_HIP, R_HIP = root_filter.filter(np.concatenate([L_SH, R_SH, L_HIP, R_HIP])).reshape(4, 3)
    _, R = compute_body_frame(L_SH, R_SH, L_HIP, R_HIP)

    origin_px = _mid(norm_landmarks, "LEFT_SHOULDER", "RIGHT_SHOULDER")[:2] * [width, height]
    origin_px = (int(origin_px[0]), int(origin_px[1]))
    axis_px_len = 0.12 * height
    cv2.circle(frame, origin_px, 6, (255, 255, 255), -1)
    for axis_idx, name in enumerate(["x", "y", "z"]):
        direction = R[:2, axis_idx] * axis_px_len  # weak perspective: drop the depth component
        tip_px = (origin_px[0] + int(direction[0]), origin_px[1] + int(direction[1]))
        cv2.arrowedLine(frame, origin_px, tip_px, AXIS_COLOR_BGR[name], 3, tipLength=0.25)
        cv2.putText(frame, name, tip_px, cv2.FONT_HERSHEY_SIMPLEX, 0.6, AXIS_COLOR_BGR[name], 2)


def _iter_pose_frames(video_path, landmarker, fps, max_frames=None):
    """Shared by the calibration pre-pass and the main playback loop: yields
    (frame_bgr, norm_landmarks, world_landmarks) per frame, with the last two
    None where no pose was detected."""
    cap = cv2.VideoCapture(video_path)
    frame_idx = 0
    try:
        while max_frames is None or frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp_ms = int(round((frame_idx / fps) * 1000))
            result = landmarker.detect_for_video(_to_mp_image(frame), timestamp_ms)
            if result.pose_landmarks and result.pose_world_landmarks:
                norm_lm = np.array([[p.x, p.y, p.z, p.visibility] for p in result.pose_landmarks[0]])
                world_lm = np.array([[p.x, p.y, p.z, p.visibility or 0.0] for p in result.pose_world_landmarks[0]])
                yield frame, norm_lm, world_lm
            else:
                yield frame, None, None
            frame_idx += 1
    finally:
        cap.release()


def _calibrate_scale(video_path, fps, width, height, n_calib_frames=10, max_frames_to_try=120):
    """Silent pre-pass: read frames from the start until n_calib_frames have a
    detected pose, accumulate bone-pair ratios, return the calibrated scale.
    Uses its own throwaway landmarker (VIDEO mode tracks across frames, so
    the real playback pass needs a fresh one starting at timestamp 0, not
    this pre-pass's internal state).

    The root filter's min_cutoff/beta are NOT calibrated here -- they're
    fixed constants (retarget.ROOT_MIN_CUTOFF/ROOT_BETA); see retarget.py's
    module docstring and FAILURE_MODES.md for why a per-video calibration
attempt was tried and dropped."""
    landmarker = _make_pose_landmarker()
    scale_calibrator = ScaleCalibrator(n_calib_frames)
    try:
        for _, norm_lm, world_lm in _iter_pose_frames(video_path, landmarker, fps, max_frames_to_try):
            if scale_calibrator.ready:
                break
            if norm_lm is not None:
                scale_calibrator.add_frame(world_lm, norm_lm, width, height)
    finally:
        landmarker.close()
    if not scale_calibrator.has_data:
        raise RuntimeError(f"no pose detected in the first {max_frames_to_try} frames -- cannot calibrate scale")
    return scale_calibrator.finalize()


def run(video_path, output_path=None, headless=False, publish_gazebo=False,
        speed=1.0, max_frames=None, side="both"):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    print("calibrating world-skeleton scale...")
    scale = _calibrate_scale(video_path, fps, width, height)
    print(f"calibrated scale = {scale:.1f} px/m, starting playback")

    root_filter = VectorOneEuroFilter(12, fps, min_cutoff=ROOT_MIN_CUTOFF, beta=ROOT_BETA)
    landmarker = _make_pose_landmarker()
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)) if output_path else None
    sides = ["right", "left"] if side == "both" else [side]
    controllers = {}
    publishers = {}
    if publish_gazebo:
        for arm_side in sides:
            controllers[arm_side] = OpenArmLiveController(fps, side=arm_side)
            publishers[arm_side] = GazeboForwardPositionPublisher(side=arm_side)

    if not headless:
        # WINDOW_NORMAL (resizable) instead of imshow's default WINDOW_AUTOSIZE
        # (fixed, can't be dragged); WINDOW_GUI_NORMAL drops the Qt backend's
        # default toolbar/statusbar chrome, leaving just the image.
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, width, height)

    n_frames, n_detected = 0, 0
    frame_period = 1.0 / max(1e-6, fps * speed)
    next_frame_time = time.monotonic()

    def spin_publishers():
        for arm_publisher in publishers.values():
            arm_publisher.spin_once()

    def spin_and_wait(deadline):
        while True:
            now = time.monotonic()
            if now >= deadline:
                break
            spin_publishers()
            sleep_time = min(0.002, max(0.0, deadline - now))
            if sleep_time > 0.0:
                time.sleep(sleep_time)

    try:
        for frame, norm_lm, world_lm in _iter_pose_frames(video_path, landmarker, fps, max_frames=max_frames):
            frame_start_time = time.monotonic()
            if norm_lm is not None:
                draw_world_skeleton(frame, world_lm, norm_lm, width, height, scale)
                draw_body_frame(frame, world_lm, norm_lm, width, height, root_filter)
                cv2.putText(frame, "cyan/magenta skeleton + axes = pose_world_landmarks (GHUM)", (10, height - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                n_detected += 1
            else:
                cv2.putText(frame, "NO POSE DETECTED", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            if controllers:
                status_parts = []
                for arm_side, controller in controllers.items():
                    q, arm_status = controller.process(world_lm)
                    status_parts.append(f"{arm_side[0]}:{arm_status}")
                    if q is not None:
                        command_dt = 1.0 / max(1e-6, fps * speed)
                        publishers[arm_side].publish(q, command_dt)
                cv2.putText(frame, " ".join(status_parts), (10, height - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
                spin_publishers()

            if writer is not None:
                writer.write(frame)
            if not headless:
                cv2.imshow(WINDOW_NAME, frame)
                next_frame_time = max(next_frame_time + frame_period, frame_start_time + frame_period)
                key = 255
                while time.monotonic() < next_frame_time:
                    spin_publishers()
                    key = cv2.waitKey(1) & 0xFF
                    if key != 255:
                        break
                if key == ord("q"):
                    break
            else:
                next_frame_time = max(next_frame_time + frame_period, frame_start_time + frame_period)
                spin_and_wait(next_frame_time)
            n_frames += 1
    finally:
        for arm_side, controller in controllers.items():
            if controller.last_q is not None:
                publishers[arm_side].publish(controller.last_q, 0.25)
        landmarker.close()
        if writer is not None:
            writer.release()
        if not headless:
            cv2.destroyAllWindows()
        for arm_publisher in publishers.values():
            arm_publisher.close()

    print(f"pose detected on {n_detected}/{n_frames} viewed frames")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default=None, help="optional mp4 to also save the overlay")
    parser.add_argument("--headless", action="store_true", help="skip the live window, only write --output")
    parser.add_argument("--publish-gazebo", action="store_true",
                        help="stream the same live MediaPipe frames through OpenArm IK to Gazebo")
    parser.add_argument("--side", choices=["right", "left", "both"], default="both",
                        help="OpenArm side to control when publishing to Gazebo")
    parser.add_argument("--speed", type=float, default=1.0, help="video/control playback speed multiplier")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames; 0 means full video")
    args = parser.parse_args()
    max_frames = None if args.max_frames == 0 else args.max_frames
    run(args.input, args.output, args.headless, args.publish_gazebo,
        args.speed, max_frames, args.side)


if __name__ == "__main__":
    main()
