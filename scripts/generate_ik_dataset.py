#!/usr/bin/env python3
"""Generate (pose_target → joint_angles) training dataset from a video.

Runs the IK solver offline with far more iterations and random restarts
than the real-time limit allows, producing higher-quality labels for
neural network training.

Usage:
    python3 scripts/generate_ik_dataset.py --input videos/sample.mp4
    python3 scripts/generate_ik_dataset.py --input videos/sample.mp4 --output data/ik_dataset.npz
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from extract_pose import extract_from_video
from ik_solver import OpenArmIK, POSE_LIKENESS_WEIGHTS
from pose_constants import LANDMARK
from retarget import (
    OPENARM_ANCHOR,
    OPENARM_ARM_LENGTH,
    ARM_BETA,
    ARM_MIN_CUTOFF,
    Retargeter,
    compute_frame_sequence,
    openarm_body_to_robot_for_side,
    to_body_frame,
)
from smoothing import one_euro_sequence

N_RESTARTS = 8
MAX_NFEV = 2000

# Disable temporal terms for offline generation: pure pose quality, no step constraint.
_OFFLINE_WEIGHTS = {**POSE_LIKENESS_WEIGHTS, "smooth": 0.0, "step_margin": 0.0}


def pose_target_to_features(pt):
    """Flatten one arm's PoseTarget to a 16D feature vector."""
    return np.concatenate([
        pt.upper_dir,       # 3D unit vector
        pt.forearm_dir,     # 3D unit vector
        pt.wrist_dir,       # 3D unit vector
        pt.arm_plane,       # 3D unit vector (arm-plane normal)
        [pt.elbow_angle],   # 1D scalar (radians)
        pt.wrist_position,  # 3D in robot frame (metres)
    ])  # total: 16D


def solve_offline(ik, pose_target, n_restarts=N_RESTARTS, max_nfev=MAX_NFEV):
    """Multiple-restart IK with a generous iteration budget.

    Uses home seed plus uniform-random restarts within joint limits.
    Returns (best_q, best_cost); q is None if every restart failed.
    """
    rng = np.random.default_rng()
    seeds = [
        ik.home_seed.copy(),
        *[rng.uniform(ik.joint_limits[:, 0], ik.joint_limits[:, 1])
          for _ in range(n_restarts - 1)],
    ]

    best_q, best_cost = None, float("inf")
    for seed in seeds:
        try:
            result = least_squares(
                lambda q: ik.pose_likeness_residual(
                    q, pose_target, seed=ik.home_seed, weights=_OFFLINE_WEIGHTS),
                seed,
                bounds=(ik.joint_limits[:, 0], ik.joint_limits[:, 1]),
                max_nfev=max_nfev,
                ftol=1e-7, xtol=1e-7, gtol=1e-7,
            )
        except Exception:
            continue

        q = result.x
        if not np.isfinite(q).all():
            continue
        if (np.any(q < ik.joint_limits[:, 0] - 1e-4)
                or np.any(q > ik.joint_limits[:, 1] + 1e-4)):
            continue

        cost = float(np.dot(result.fun, result.fun))
        if cost < best_cost:
            best_cost, best_q = cost, q.copy()

    return best_q, best_cost


def generate_dataset(video_path, output_path, delegate="cpu",
                     n_restarts=N_RESTARTS, max_nfev=MAX_NFEV):
    print(f"extracting pose landmarks from {video_path} ...")
    data = extract_from_video(video_path, delegate=delegate)
    pose_world = data["pose_world"]   # (T, 33, 4)
    present = data["pose_present"]    # (T,) bool
    fps = float(data["fps"])
    T = len(present)
    print(f"  {T} frames @ {fps:.1f} fps, pose detected on {int(present.sum())} frames")

    # Hold-last-good fill for missing detections (same logic as retarget.py).
    hold = np.full(T, -1, dtype=int)
    last = -1
    for t in range(T):
        if present[t]:
            last = t
        hold[t] = last
    valid = hold >= 0
    if not valid.any():
        raise RuntimeError("no pose detected in this video")
    hold[~valid] = hold[valid][0]

    # Stable body frames.
    root_idx = [LANDMARK[k] for k in
                ("LEFT_SHOULDER", "RIGHT_SHOULDER", "LEFT_HIP", "RIGHT_HIP")]
    raw_root = pose_world[hold][:, root_idx, :3]   # (T, 4, 3)
    frames = compute_frame_sequence(raw_root, fps)  # list[(origin, R)]

    # Body-frame shoulder/elbow/wrist per side, with One Euro smoothing.
    sides = ("left", "right")
    lm_idx = {s: {k: LANDMARK[f"{s.upper()}_{k}"]
                  for k in ("SHOULDER", "ELBOW", "WRIST")}
              for s in sides}

    body = {}
    for side in sides:
        raw_S, raw_E, raw_W = [], [], []
        for t in range(T):
            f = pose_world[hold[t]]
            origin, R = frames[t]
            raw_S.append(to_body_frame(f[lm_idx[side]["SHOULDER"], :3], origin, R))
            raw_E.append(to_body_frame(f[lm_idx[side]["ELBOW"],    :3], origin, R))
            raw_W.append(to_body_frame(f[lm_idx[side]["WRIST"],    :3], origin, R))

        stacked = np.concatenate(
            [np.array(raw_S), np.array(raw_E), np.array(raw_W)], axis=1)  # (T, 9)
        stacked = one_euro_sequence(stacked, fps,
                                    min_cutoff=ARM_MIN_CUTOFF, beta=ARM_BETA)
        body[side] = dict(S=stacked[:, :3], E=stacked[:, 3:6], W=stacked[:, 6:])

    # Calibrate one Retargeter per side from the first 10 valid frames.
    retargeters = {}
    for side in sides:
        rt = Retargeter(
            robot_arm_length=OPENARM_ARM_LENGTH,
            robot_anchor=OPENARM_ANCHOR,
            body_to_robot=openarm_body_to_robot_for_side(side),
        )
        calib = [(body[side]["S"][t], body[side]["E"][t], body[side]["W"][t])
                 for t in range(T) if valid[t]][:10]
        rt.calibrate(calib)
        retargeters[side] = rt

    iks = {side: OpenArmIK(side=side) for side in sides}

    # Main loop: one IK solve per side per valid frame.
    feat = {s: [] for s in sides}
    joints = {s: [] for s in sides}
    costs = {s: [] for s in sides}
    good_frames = []

    n_valid = int(valid.sum())
    t0 = time.monotonic()
    done = 0

    for t in range(T):
        if not valid[t]:
            continue

        ok = True
        f_feat, f_joints, f_costs = {}, {}, {}
        for side in sides:
            try:
                pt = retargeters[side].frame_to_pose_target(
                    body[side]["S"][t], body[side]["E"][t], body[side]["W"][t])
            except ValueError:
                ok = False
                break

            q, c = solve_offline(iks[side], pt, n_restarts, max_nfev)
            if q is None:
                ok = False
                break

            f_feat[side] = pose_target_to_features(pt)
            f_joints[side] = q
            f_costs[side] = c

        if ok:
            for side in sides:
                feat[side].append(f_feat[side])
                joints[side].append(f_joints[side])
                costs[side].append(f_costs[side])
            good_frames.append(t)

        done += 1
        if done % 20 == 0 or done == n_valid:
            elapsed = time.monotonic() - t0
            eta = elapsed / done * (n_valid - done)
            print(f"  [{done}/{n_valid}]  {len(good_frames)} valid samples  "
                  f"elapsed {elapsed:.0f}s  ETA {eta:.0f}s", flush=True)

    n = len(good_frames)
    print(f"\n{n} usable samples from {n_valid} detected frames")

    feat_both = np.hstack([np.array(feat["left"]), np.array(feat["right"])])    # (N, 32)
    joints_both = np.hstack([np.array(joints["left"]), np.array(joints["right"])])  # (N, 14)
    all_costs = np.concatenate([costs["left"], costs["right"]])
    print(f"IK residual cost:  mean={all_costs.mean():.3f}  "
          f"p95={np.percentile(all_costs, 95):.3f}  max={all_costs.max():.3f}")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        # Per-arm arrays (useful for single-arm experiments or diagnostics)
        features_left=np.array(feat["left"]),     # (N, 16)
        features_right=np.array(feat["right"]),   # (N, 16)
        joints_left=np.array(joints["left"]),     # (N, 7)
        joints_right=np.array(joints["right"]),   # (N, 7)
        costs_left=np.array(costs["left"]),       # (N,)
        costs_right=np.array(costs["right"]),     # (N,)
        # Combined arrays: these are the neural network's input/output
        features_both=feat_both,                  # (N, 32) ← model input
        joints_both=joints_both,                  # (N, 14) ← model output
        frame_indices=np.array(good_frames),
        fps=fps,
    )
    print(f"saved → {output_path}")
    print(f"  features_both : {feat_both.shape}    (32D input)")
    print(f"  joints_both   : {joints_both.shape}    (14D output)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",    default="videos/sample.mp4",
                        help="source video file")
    parser.add_argument("--output",   default="data/ik_dataset.npz",
                        help="where to write the .npz dataset")
    parser.add_argument("--delegate", choices=["cpu", "gpu"], default="cpu",
                        help="MediaPipe delegate for pose extraction")
    parser.add_argument("--restarts", type=int, default=N_RESTARTS,
                        help="IK random restarts per frame per arm")
    parser.add_argument("--max-nfev", type=int, default=MAX_NFEV,
                        help="max optimizer iterations per restart")
    args = parser.parse_args()
    generate_dataset(args.input, args.output, args.delegate,
                     args.restarts, args.max_nfev)


if __name__ == "__main__":
    main()
