"""Per-frame body (and optional hand) keypoint extraction from a pre-recorded
video file using the MediaPipe Tasks API.

Deliberately uses the VIDEO running mode (`detect_for_video`, fed real frame
timestamps from the source file) rather than the IMAGE mode looped frame by
frame: VIDEO mode enables MediaPipe's own cross-frame tracking, which is
where most of the "is this jittery" difference between MediaPipe and a
per-frame detector (e.g. YOLO-pose) comes from. See PandaIK/Retargeter for
the rest of the pipeline -- this module only produces raw landmark arrays.
"""
import argparse
import os

import cv2
import numpy as np
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
# heavy, not lite: this project processes pre-recorded video offline, so the
# heavy model's ~3x slower inference doesn't matter, and it measurably
# reduces frame-to-frame jitter (2.13 vs 2.95 deg/frame RMS on a real test
# clip -- see FAILURE_MODES.md #7) for free.
POSE_MODEL_PATH = os.path.join(_MODEL_DIR, "pose_landmarker_heavy.task")
HAND_MODEL_PATH = os.path.join(_MODEL_DIR, "hand_landmarker.task")

NUM_POSE_LANDMARKS = 33
NUM_HAND_LANDMARKS = 21

# MediaPipe Pose landmark indices we actually use downstream.
LANDMARK = {
    "LEFT_SHOULDER": 11, "RIGHT_SHOULDER": 12,
    "LEFT_ELBOW": 13, "RIGHT_ELBOW": 14,
    "LEFT_WRIST": 15, "RIGHT_WRIST": 16,
    "LEFT_HIP": 23, "RIGHT_HIP": 24,
}


def _make_pose_landmarker(model_path=POSE_MODEL_PATH):
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    return vision.PoseLandmarker.create_from_options(options)


def _make_hand_landmarker(model_path=HAND_MODEL_PATH):
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    return vision.HandLandmarker.create_from_options(options)


def extract_from_video(video_path, with_hands=False):
    """Returns a dict of per-frame arrays:
      - "pose": (T, 33, 4) array of (x, y, z, visibility), normalized image coords
                (x, y in [0,1] relative to frame size; z is MediaPipe's relative-depth
                estimate, NOT metric). Used only for drawing overlays on the source
                video -- pixel positions need image-space coordinates.
      - "pose_world": (T, 33, 4) array of (x, y, z, visibility), REAL-WORLD METRIC
                coordinates in meters, origin at the hip midpoint. This is what
                retarget.py actually uses for all geometry: BlazePose's world-landmark
                head is trained against Google's GHUM statistical body model, so it
                carries population-level anatomical proportions as an implicit prior --
                empirically ~80% less frame-to-frame jitter than deriving the same
                geometry from the normalized "pose" field, with zero added latency
                (same forward pass, different output head). See FAILURE_MODES.md #7.
      - "pose_present": (T,) bool, False on frames where no person was detected
      - "hands"/"hands_present" (only if with_hands=True): same shape idea, (T, 2, 21, 3)
        with up to 2 hands; absent hands are filled with NaN.
      - "fps": float, the source video's frame rate (frames are processed in VIDEO mode
        using this for the timestamp clock MediaPipe's tracker expects)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    pose_landmarker = _make_pose_landmarker()
    hand_landmarker = _make_hand_landmarker() if with_hands else None

    poses, poses_world, pose_present = [], [], []
    hands, hands_present = [], []

    frame_idx = 0
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            timestamp_ms = int(round((frame_idx / fps) * 1000))
            mp_image = _to_mp_image(frame_bgr)

            pose_result = pose_landmarker.detect_for_video(mp_image, timestamp_ms)
            if pose_result.pose_landmarks and pose_result.pose_world_landmarks:
                lm, wlm = pose_result.pose_landmarks[0], pose_result.pose_world_landmarks[0]
                poses.append([[p.x, p.y, p.z, p.visibility] for p in lm])
                poses_world.append([[p.x, p.y, p.z, p.visibility or 0.0] for p in wlm])
                pose_present.append(True)
            else:
                poses.append(np.full((NUM_POSE_LANDMARKS, 4), np.nan).tolist())
                poses_world.append(np.full((NUM_POSE_LANDMARKS, 4), np.nan).tolist())
                pose_present.append(False)

            if with_hands:
                hand_result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
                frame_hands = np.full((2, NUM_HAND_LANDMARKS, 3), np.nan)
                for h_idx, lm in enumerate(hand_result.hand_landmarks[:2]):
                    frame_hands[h_idx] = [[p.x, p.y, p.z] for p in lm]
                hands.append(frame_hands)
                hands_present.append(len(hand_result.hand_landmarks) > 0)

            frame_idx += 1
    finally:
        cap.release()
        pose_landmarker.close()
        if hand_landmarker is not None:
            hand_landmarker.close()

    out = {
        "pose": np.array(poses, dtype=float),
        "pose_world": np.array(poses_world, dtype=float),
        "pose_present": np.array(pose_present, dtype=bool),
        "fps": fps,
    }
    if with_hands:
        out["hands"] = np.array(hands, dtype=float)
        out["hands_present"] = np.array(hands_present, dtype=bool)
    return out


def _to_mp_image(frame_bgr):
    import mediapipe as mp
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)


# Skeleton connections drawn by the overlay video, body-only (enough to
# visually sanity-check that landmarks track the real joints).
_POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
]


def write_overlay_video(video_path, pose_array, pose_present, fps, out_path):
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx < len(pose_present) and pose_present[frame_idx]:
            lm = pose_array[frame_idx]
            pts = [(int(x * width), int(y * height)) for x, y, _, _ in lm]
            for a, b in _POSE_CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
            for x, y in pts:
                cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)
        else:
            cv2.putText(frame, "NO POSE DETECTED", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True, help="path to write keypoints .npz")
    parser.add_argument("--overlay-video", default=None, help="optional skeleton-overlay mp4 for visual sanity check")
    parser.add_argument("--with-hands", action="store_true")
    args = parser.parse_args()

    result = extract_from_video(args.input, with_hands=args.with_hands)
    detected = int(result["pose_present"].sum())
    total = len(result["pose_present"])
    print(f"pose detected on {detected}/{total} frames ({100 * detected / max(total, 1):.1f}%)")

    np.savez(args.output, **result)
    print(f"wrote {args.output}")

    if args.overlay_video:
        write_overlay_video(args.input, result["pose"], result["pose_present"], result["fps"], args.overlay_video)
        print(f"wrote {args.overlay_video}")


if __name__ == "__main__":
    main()
