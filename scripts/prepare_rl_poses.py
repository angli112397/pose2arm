#!/usr/bin/env python3
"""Extract target pose features from a dance video for RL training.

Runs MediaPipe pose extraction + retargeting pipeline and saves the
per-frame PoseTarget features that the RL environment samples as goals.

Output arrays (all in each arm's local base frame):
  target_obs  (N, 18) = [upper_dir_L(3), fore_dir_L(3), wrist_pos_L(3),
                          upper_dir_R(3), fore_dir_R(3), wrist_pos_R(3)]
  frame_valid (N,)    = bool mask of usable frames

Usage:
    python3 scripts/prepare_rl_poses.py --input videos/sample.mp4
"""
import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from extract_pose import extract_from_video
from pose_constants import LANDMARK
from retarget import (
    OPENARM_ANCHOR, OPENARM_ARM_LENGTH, ARM_BETA, ARM_MIN_CUTOFF,
    Retargeter, compute_frame_sequence, openarm_body_to_robot_for_side,
    to_body_frame,
)
from smoothing import one_euro_sequence


def prepare_poses(video_path, output_path, delegate="cpu"):
    print(f"extracting pose from {video_path} ...")
    data = extract_from_video(video_path, delegate=delegate)
    pose_world = data["pose_world"]   # (T, 33, 4)
    present = data["pose_present"]    # (T,) bool
    fps = float(data["fps"])
    T = len(present)
    print(f"  {T} frames @ {fps:.1f} fps, detected {int(present.sum())}")

    # Hold-last-good fill
    hold = np.full(T, -1, dtype=int)
    last = -1
    for t in range(T):
        if present[t]:
            last = t
        hold[t] = last
    valid = hold >= 0
    if not valid.any():
        raise RuntimeError("no pose detected")
    hold[~valid] = hold[valid][0]

    # Stable body frames
    root_idx = [LANDMARK[k] for k in
                ("LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP")]
    raw_root = pose_world[hold][:, root_idx, :3]
    frames = compute_frame_sequence(raw_root, fps)

    sides = ("left", "right")
    lm_idx = {s: {k: LANDMARK[f"{s.upper()}_{k}"]
                  for k in ("SHOULDER", "ELBOW", "WRIST")} for s in sides}

    # Body-frame SEW with One Euro smoothing
    body = {}
    for side in sides:
        raw = [[], [], []]
        for t in range(T):
            f = pose_world[hold[t]]
            o, R = frames[t]
            raw[0].append(to_body_frame(f[lm_idx[side]["SHOULDER"], :3], o, R))
            raw[1].append(to_body_frame(f[lm_idx[side]["ELBOW"],    :3], o, R))
            raw[2].append(to_body_frame(f[lm_idx[side]["WRIST"],    :3], o, R))
        stacked = np.concatenate(
            [np.array(raw[0]), np.array(raw[1]), np.array(raw[2])], axis=1)
        stacked = one_euro_sequence(stacked, fps,
                                    min_cutoff=ARM_MIN_CUTOFF, beta=ARM_BETA)
        body[side] = dict(S=stacked[:, :3], E=stacked[:, 3:6], W=stacked[:, 6:])

    # Retargeters
    retargeters = {}
    for side in sides:
        rt = Retargeter(robot_arm_length=OPENARM_ARM_LENGTH,
                        robot_anchor=OPENARM_ANCHOR,
                        body_to_robot=openarm_body_to_robot_for_side(side))
        calib = [(body[side]["S"][t], body[side]["E"][t], body[side]["W"][t])
                 for t in range(T) if valid[t]][:10]
        rt.calibrate(calib)
        retargeters[side] = rt

    # Build target_obs (N, 24) — only keep frames where both arms succeed
    # layout per arm: upper_dir(3) fore_dir(3) wrist_pos(3) arm_plane(3) = 12D × 2 arms
    target_obs_list = []
    good_frames = []

    for t in range(T):
        if not valid[t]:
            continue
        row = []
        ok = True
        for side in sides:
            try:
                pt = retargeters[side].frame_to_pose_target(
                    body[side]["S"][t], body[side]["E"][t], body[side]["W"][t])
            except ValueError:
                ok = False
                break
            row.extend([pt.upper_dir, pt.forearm_dir, pt.wrist_position, pt.arm_plane])
        if ok:
            target_obs_list.append(np.concatenate(row))  # (24,)
            good_frames.append(t)

    target_obs = np.array(target_obs_list, dtype=np.float32)  # (N, 24)
    print(f"  {len(good_frames)} usable target poses")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path,
             target_obs=target_obs,       # (N, 24) ← RL goal sampling
             frame_indices=np.array(good_frames),
             fps=fps)
    print(f"saved → {output_path}")
    print(f"  target_obs shape: {target_obs.shape}  (12D per arm × 2)")
    print(f"  wrist_pos range L: {target_obs[:, 6:9].min():.3f} … {target_obs[:, 6:9].max():.3f} m")
    print(f"  wrist_pos range R: {target_obs[:, 18:21].min():.3f} … {target_obs[:, 18:21].max():.3f} m")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",    default="videos/sample.mp4")
    parser.add_argument("--output",   default="data/rl_poses.npz")
    parser.add_argument("--delegate", choices=["cpu", "gpu"], default="cpu")
    args = parser.parse_args()
    prepare_poses(args.input, args.output, args.delegate)


if __name__ == "__main__":
    main()
