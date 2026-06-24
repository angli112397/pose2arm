"""Day 4 cross-validation: ikpy and PyBullet must agree on forward kinematics
for the same joint angles, and an IK solve must round-trip back to its target.

Run: python3 scripts/smoke_test_sim_ik.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ik_solver import PandaIK
from sim_arm import PandaSim


def test_fk_agreement():
    ik = PandaIK()
    sim = PandaSim(gui=False)

    test_angles = [0.2, -0.4, 0.1, -1.8, 0.05, 1.2, 0.3]
    ikpy_pos, _ = ik.forward_kinematics(test_angles)

    sim.set_joint_angles(test_angles)
    bullet_pos, _ = sim.get_ee_pose()

    err = np.linalg.norm(ikpy_pos - bullet_pos)
    print(f"[FK agreement] ikpy={np.round(ikpy_pos, 4)} pybullet={np.round(bullet_pos, 4)} err={err:.2e} m")
    assert err < 1e-4, "ikpy and PyBullet disagree on forward kinematics for the same joint angles"

    sim.disconnect()


def test_ik_roundtrip():
    ik = PandaIK()
    sim = PandaSim(gui=False)

    targets = [
        np.array([0.4, 0.0, 0.5]),
        np.array([0.3, 0.3, 0.6]),
        np.array([0.5, -0.2, 0.3]),
    ]
    for target in targets:
        angles = ik.solve(target)
        sim.set_joint_angles(angles)
        achieved, _ = sim.get_ee_pose()
        err = np.linalg.norm(achieved - target)
        print(f"[IK roundtrip] target={target} achieved={np.round(achieved, 4)} err={err:.4f} m")
        assert err < 0.01, f"IK solution for {target} did not converge (err={err:.4f} m)"

    sim.disconnect()


def test_render_smoke():
    sim = PandaSim(gui=False)
    sim.set_joint_angles([0.0, -0.3, 0.0, -1.6, 0.0, 1.2, 0.0])
    frame = sim.render_frame()
    print(f"[render] frame shape={frame.shape} dtype={frame.dtype} mean_pixel={frame.mean():.1f}")
    assert frame.shape == (480, 640, 3)
    assert frame.mean() > 0, "rendered frame is all black -- camera/lighting setup is likely wrong"
    sim.disconnect()


if __name__ == "__main__":
    test_fk_agreement()
    test_ik_roundtrip()
    test_render_smoke()
    print("All Day 4 sim/IK smoke tests passed.")
