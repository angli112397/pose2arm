"""Quantified A/B comparison between two retargeting runs (typically
"no smoothing" vs "one_euro smoothing"), mirroring the tarantula project's
"RL off vs RL on" comparison-table style: same input, two conditions, a
small number of numbers that actually say something.

Expects each input .npz (as written by pipeline.py) to contain:
  - "joint_angles"     (T, 7)  solved arm joint angles per frame
  - "ee_positions"     (T, 3)  achieved end-effector position per frame (from sim FK)
  - "target_positions" (T, 3)  retargeting target fed to the IK solver per frame
  - "fps"              scalar  source video frame rate
"""
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IK_JUMP_THRESHOLD_RAD = 0.2  # matches the tilt-style "threshold time" framing in tarantula's README


def tracking_rmse(ee_positions, target_positions):
    err = np.linalg.norm(ee_positions - target_positions, axis=1)
    return float(np.sqrt(np.mean(err ** 2)))


def jerk_series(joint_angles, fps):
    """Third time-derivative of the joint-angle trajectory, per frame, as an
    L2 norm across joints -- a standard smoothness metric for motion that
    doesn't require any ground truth, just the trajectory itself."""
    dt = 1.0 / fps
    d1 = np.diff(joint_angles, axis=0) / dt
    d2 = np.diff(d1, axis=0) / dt
    d3 = np.diff(d2, axis=0) / dt
    return np.linalg.norm(d3, axis=1)


def ik_jump_count(joint_angles, threshold=IK_JUMP_THRESHOLD_RAD):
    deltas = np.linalg.norm(np.diff(joint_angles, axis=0), axis=1)
    return int(np.sum(deltas > threshold))


def compute_metrics(npz_path, label):
    data = np.load(npz_path)
    joint_angles, fps = data["joint_angles"], float(data["fps"])
    jerk = jerk_series(joint_angles, fps)
    return {
        "label": label,
        "tracking_rmse_m": tracking_rmse(data["ee_positions"], data["target_positions"]),
        "jerk_rms": float(np.sqrt(np.mean(jerk ** 2))),
        "ik_jump_count": ik_jump_count(joint_angles),
        "n_frames": len(joint_angles),
        "_joint_angles": joint_angles,
        "_jerk": jerk,
        "_fps": fps,
    }


def write_csv(metrics_list, out_path):
    fields = ["label", "tracking_rmse_m", "jerk_rms", "ik_jump_count", "n_frames"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for m in metrics_list:
            writer.writerow({k: m[k] for k in fields})


def write_comparison_figure(raw_metrics, smoothed_metrics, out_path, joint_index=1):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    t_raw = np.arange(len(raw_metrics["_joint_angles"])) / raw_metrics["_fps"]
    t_smoothed = np.arange(len(smoothed_metrics["_joint_angles"])) / smoothed_metrics["_fps"]
    axes[0].plot(t_raw, raw_metrics["_joint_angles"][:, joint_index], label="no smoothing", alpha=0.8)
    axes[0].plot(t_smoothed, smoothed_metrics["_joint_angles"][:, joint_index], label="one_euro", alpha=0.8)
    axes[0].set_xlabel("time (s)")
    axes[0].set_ylabel(f"panda_joint{joint_index + 1} angle (rad)")
    axes[0].set_title("Joint angle trajectory")
    axes[0].legend()

    labels = ["no smoothing", "one_euro"]
    jerks = [raw_metrics["jerk_rms"], smoothed_metrics["jerk_rms"]]
    reduction = 100 * (jerks[0] - jerks[1]) / jerks[0] if jerks[0] > 0 else 0.0
    axes[1].bar(labels, jerks, color=["#888888", "#2a7de1"])
    axes[1].set_ylabel("jerk RMS (rad/s^3)")
    axes[1].set_title(f"Jerk comparison ({reduction:.0f}% reduction)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return reduction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--smoothed", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-fig", required=True)
    args = parser.parse_args()

    raw_metrics = compute_metrics(args.raw, "no_smoothing")
    smoothed_metrics = compute_metrics(args.smoothed, "one_euro")

    write_csv([raw_metrics, smoothed_metrics], args.output_csv)
    reduction = write_comparison_figure(raw_metrics, smoothed_metrics, args.output_fig)

    print(f"{'metric':<20}{'no_smoothing':>15}{'one_euro':>15}")
    print(f"{'tracking RMSE (m)':<20}{raw_metrics['tracking_rmse_m']:>15.4f}{smoothed_metrics['tracking_rmse_m']:>15.4f}")
    print(f"{'jerk RMS':<20}{raw_metrics['jerk_rms']:>15.2f}{smoothed_metrics['jerk_rms']:>15.2f}")
    print(f"{'IK jump count':<20}{raw_metrics['ik_jump_count']:>15d}{smoothed_metrics['ik_jump_count']:>15d}")
    print(f"jerk reduction: {reduction:.1f}%")
    print(f"wrote {args.output_csv}")
    print(f"wrote {args.output_fig}")


if __name__ == "__main__":
    main()
