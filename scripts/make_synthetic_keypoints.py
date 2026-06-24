"""Dev-only synthetic keypoint generator, shaped exactly like extract_pose.py's
output (pose/pose_world (T,33,4), pose_present (T,), fps), so the rest of the
pipeline (retarget.py -> sim_arm.py -> evaluate.py) can be dry-run end to end
without a real video. This is a placeholder for the real extraction step, not
a substitute for testing on real footage -- it has no detection failures, no
occlusion, and no real camera noise characteristics, only Gaussian jitter
standing in for them. pose_world is just a copy of pose here (both already in
roughly-metric synthetic units) -- retarget.py reads pose_world.

Run: python3 scripts/make_synthetic_keypoints.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from extract_pose import LANDMARK, NUM_POSE_LANDMARKS


def make_synthetic_keypoints(n_frames=90, fps=30.0, noise_std=0.012, seed=0):
    rng = np.random.default_rng(seed)

    L_SH, R_SH = np.array([-0.2, 1.4, 0.0]), np.array([0.2, 1.4, 0.0])
    L_HIP, R_HIP = np.array([-0.15, 0.9, 0.0]), np.array([0.15, 0.9, 0.0])

    t = np.linspace(0, 3 * np.pi, n_frames)  # ~1.5 slow swing cycles
    swing = (1 - np.cos(t)) / 2  # 0 -> 1 -> 0 -> 1 ..., smooth start/stop

    pose = np.zeros((n_frames, NUM_POSE_LANDMARKS, 4))
    pose[:, :, 3] = 1.0  # visibility

    for i in range(n_frames):
        elbow = R_SH + np.array([0.0, 0.0, -0.3])
        wrist = elbow + np.array([0.0, 0.3 * swing[i], -0.3 * (1 - swing[i])])

        def jitter(p):
            return p + rng.normal(scale=noise_std, size=3)

        pose[i, LANDMARK["LEFT_SHOULDER"], :3] = jitter(L_SH)
        pose[i, LANDMARK["RIGHT_SHOULDER"], :3] = jitter(R_SH)
        pose[i, LANDMARK["LEFT_HIP"], :3] = jitter(L_HIP)
        pose[i, LANDMARK["RIGHT_HIP"], :3] = jitter(R_HIP)
        pose[i, LANDMARK["RIGHT_ELBOW"], :3] = jitter(elbow)
        pose[i, LANDMARK["RIGHT_WRIST"], :3] = jitter(wrist)

    return {"pose": pose, "pose_world": pose.copy(), "pose_present": np.ones(n_frames, dtype=bool), "fps": fps}


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "_dev_synthetic_keypoints.npz")
    np.savez(out_path, **make_synthetic_keypoints())
    print(f"wrote {out_path}")
