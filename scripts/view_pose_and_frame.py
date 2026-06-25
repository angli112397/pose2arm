#!/usr/bin/env python3
"""Real-time pose2arm demo.

Displays the source video at video-clock speed, overlays the latest completed
MediaPipe pose_world skeleton, and forwards that same latest pose into the
dual OpenArm IK/Gazebo command path. MediaPipe runs in LIVE_STREAM mode so a
slow inference result cannot block video display; stale pending results are
dropped in favor of the newest available pose.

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
import threading
import time

import cv2
import numpy as np
from mediapipe.tasks.python import vision

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, REPO_ROOT)

from extract_pose import _make_pose_landmarker, _to_mp_image
from openarm_live import OpenArmIKForwarder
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
            norm_lm, world_lm = _pose_arrays_from_result(result)
            yield frame, norm_lm, world_lm
            frame_idx += 1
    finally:
        cap.release()


def _pose_arrays_from_result(result):
    if result.pose_landmarks and result.pose_world_landmarks:
        norm_lm = np.array([[p.x, p.y, p.z, p.visibility] for p in result.pose_landmarks[0]])
        world_lm = np.array([[p.x, p.y, p.z, p.visibility or 0.0] for p in result.pose_world_landmarks[0]])
        return norm_lm, world_lm
    return None, None


def _calibrate_scale(video_path, fps, width, height, delegate="cpu", n_calib_frames=10, max_frames_to_try=120):
    """Silent pre-pass: read frames from the start until n_calib_frames have a
    detected pose, accumulate bone-pair ratios, return the calibrated scale.
    Uses its own throwaway landmarker (VIDEO mode tracks across frames, so
    the real playback pass needs a fresh one starting at timestamp 0, not
    this pre-pass's internal state).

    The root filter's min_cutoff/beta are NOT calibrated here -- they're
    fixed constants (retarget.ROOT_MIN_CUTOFF/ROOT_BETA); see retarget.py's
    module docstring and FAILURE_MODES.md for why a per-video calibration
attempt was tried and dropped."""
    landmarker = _make_pose_landmarker(delegate=delegate)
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


def run_demo(video_path, headless=False, publish_gazebo=True, max_frames=None,
             delegate="gpu", profile=False):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("calibrating world-skeleton scale...")
    scale = _calibrate_scale(video_path, fps, width, height, delegate=delegate)
    print(f"calibrated scale = {scale:.1f} px/m, starting live playback")

    root_filter = VectorOneEuroFilter(12, fps, min_cutoff=ROOT_MIN_CUTOFF, beta=ROOT_BETA)

    shared = {
        "latest": None,
        "pending": {},
        "submitted": 0,
        "completed": 0,
        "detected": 0,
        "dropped_pending": 0,
    }
    lock = threading.Lock()

    def on_result(result, _output_image, timestamp_ms):
        norm_lm, world_lm = _pose_arrays_from_result(result)
        with lock:
            item = shared["pending"].pop(int(timestamp_ms), None)
            if item is None:
                return
            frame_idx = item
            shared["completed"] += 1
            if norm_lm is not None:
                shared["detected"] += 1
            shared["latest"] = {
                "frame_idx": frame_idx,
                "timestamp_ms": int(timestamp_ms),
                "norm_lm": norm_lm,
                "world_lm": world_lm,
                "completed_at": time.monotonic(),
            }
            old_keys = sorted(shared["pending"])[:-8]
            for key in old_keys:
                shared["pending"].pop(key, None)
                shared["dropped_pending"] += 1

    landmarker = _make_pose_landmarker(
        delegate=delegate,
        running_mode=vision.RunningMode.LIVE_STREAM,
        result_callback=on_result,
    )

    if not headless:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, width, height)

    frame_period = 1.0 / max(1e-6, fps)
    next_submit_time = time.monotonic()
    frame_idx = 0
    video_done = False
    displayed_frames = 0
    detected_display_frames = 0
    last_display = None
    quit_requested = False
    end_grace_deadline = None
    ik_forwarder = OpenArmIKForwarder(fps, side="both", profile=profile) if publish_gazebo else None

    try:
        while not quit_requested:
            now = time.monotonic()
            if not video_done and now >= next_submit_time:
                if max_frames is not None and frame_idx >= max_frames:
                    video_done = True
                    end_grace_deadline = now + 1.0
                else:
                    ok, frame = cap.read()
                    if not ok:
                        video_done = True
                        end_grace_deadline = now + 1.0
                    else:
                        timestamp_ms = int(round((frame_idx / fps) * 1000))
                        with lock:
                            shared["pending"][timestamp_ms] = frame_idx
                            shared["submitted"] += 1
                            old_keys = sorted(shared["pending"])[:-8]
                            for key in old_keys:
                                shared["pending"].pop(key, None)
                                shared["dropped_pending"] += 1
                        landmarker.detect_async(_to_mp_image(frame), timestamp_ms)
                        display_frame = frame.copy()
                        latest = None
                        with lock:
                            if shared["latest"] is not None:
                                latest = shared["latest"].copy()

                        if latest is not None and latest["norm_lm"] is not None:
                            draw_world_skeleton(display_frame, latest["world_lm"], latest["norm_lm"], width, height, scale)
                            draw_body_frame(display_frame, latest["world_lm"], latest["norm_lm"], width, height, root_filter)
                            detected_display_frames += 1
                            if ik_forwarder is not None:
                                ik_forwarder.submit_latest_pose(
                                    latest["world_lm"],
                                    latest["frame_idx"],
                                    latest["timestamp_ms"],
                                    command_dt=frame_period,
                                )
                        elif latest is not None:
                            cv2.putText(display_frame, "LATEST RESULT: NO POSE", (20, 40),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                        if latest is None:
                            cv2.putText(display_frame, "waiting for first async pose result", (20, 40),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                        else:
                            lag_frames = frame_idx - latest["frame_idx"]
                            lag_ms = timestamp_ms - latest["timestamp_ms"]
                            status_text = ik_forwarder.status_text if ik_forwarder is not None else ""
                            cv2.putText(
                                display_frame,
                                f"video frame={frame_idx} pose frame={latest['frame_idx']} lag={lag_frames}f/{lag_ms:.0f}ms {status_text}",
                                (10, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
                            result_age_ms = 1000.0 * max(0.0, time.monotonic() - latest["completed_at"])
                            cv2.putText(display_frame, f"video-clock async display; latest result age={result_age_ms:.1f}ms",
                                        (10, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                            if profile and ik_forwarder is not None:
                                cv2.putText(display_frame, ik_forwarder.profile_text[:150],
                                            (10, height - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)

                        last_display = display_frame
                        displayed_frames += 1
                        frame_idx += 1
                        next_submit_time += frame_period

            if not headless and last_display is not None:
                cv2.imshow(WINDOW_NAME, last_display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    quit_requested = True

            if video_done and (end_grace_deadline is None or time.monotonic() >= end_grace_deadline):
                break
            time.sleep(0.001)
    finally:
        cap.release()
        landmarker.close()
        if not headless:
            cv2.destroyAllWindows()
        if ik_forwarder is not None:
            ik_forwarder.close()

    with lock:
        submitted = shared["submitted"]
        completed = shared["completed"]
        detected = shared["detected"]
        dropped_pending = shared["dropped_pending"]
    print(
        f"async pose detected on {detected}/{completed} completed results; "
        f"submitted {submitted} frames; pending_dropped {dropped_pending}; "
        f"displayed {detected_display_frames}/{displayed_frames} frames with latest pose"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="videos/sample.mp4")
    parser.add_argument("--headless", action="store_true", help="skip the live window")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames; 0 means full video")
    parser.add_argument("--delegate", choices=["gpu", "cpu"], default="gpu",
                        help="MediaPipe inference delegate")
    parser.add_argument("--profile", action="store_true",
                        help="print lightweight timing stats for the IK forwarder")
    parser.add_argument("--no-gazebo", action="store_true",
                        help="show the MediaPipe overlay without publishing arm commands")
    args = parser.parse_args()
    max_frames = None if args.max_frames == 0 else args.max_frames
    run_demo(args.input, args.headless, not args.no_gazebo, max_frames, args.delegate, args.profile)


if __name__ == "__main__":
    main()
