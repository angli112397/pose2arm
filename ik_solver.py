"""IK solving for the Panda arm via ikpy, kept independent of the simulator backend.

Links in the ikpy chain: [0] fixed base, [1..7] panda_joint1..7 (the only
IK-active links), [8] panda_joint8 (fixed), [9] panda_hand_joint (fixed),
[10] panda_finger_joint1. ikpy resolves panda_hand's three-way branch (left
finger / right finger / grasptarget) by walking into the first child it
finds in the URDF, panda_finger_joint1 -> panda_leftfinger. We keep that as
the canonical end-effector frame (finger pinned at 0 on both the ikpy and
PyBullet side) instead of fighting ikpy's branch selection: the few-cm
offset from the true hand center is immaterial for this retargeting demo,
and using the identical frame in both libraries makes the ikpy/PyBullet
cross-validation exact rather than approximate (see sim_arm.EE_LINK_INDEX).
"""
import os

import numpy as np
import pybullet_data
from ikpy.chain import Chain

PANDA_URDF = os.path.join(pybullet_data.getDataPath(), "franka_panda", "panda.urdf")
ACTIVE_MASK = [False, True, True, True, True, True, True, True, False, False, False]
NUM_ARM_JOINTS = 7

# All-zero is a singular seed for this chain: ikpy's SLSQP solver gets stuck
# at it and silently returns the input unchanged instead of converging.
# Always warm-start from a bent-elbow home pose (or the previous frame's
# solution) instead.
HOME_SEED = np.array([0.0, -0.3, 0.0, -1.6, 0.0, 1.2, 0.0])


def build_chain():
    return Chain.from_urdf_file(PANDA_URDF, base_elements=["panda_link0"], active_links_mask=ACTIVE_MASK)


class PandaIK:
    def __init__(self):
        self.chain = build_chain()
        self._last_solution = None

    def solve(self, target_position, target_orientation=None):
        """Solve IK for a target end-effector position (and optional 3x3 orientation),
        warm-started from the previous frame's solution for both temporal continuity
        and to avoid the all-zero singularity."""
        full_seed = np.zeros(len(self.chain.links))
        seed = self._last_solution if self._last_solution is not None else HOME_SEED
        full_seed[1:1 + NUM_ARM_JOINTS] = seed

        if target_orientation is not None:
            full = self.chain.inverse_kinematics(
                target_position, target_orientation, orientation_mode="all",
                initial_position=full_seed)
        else:
            full = self.chain.inverse_kinematics(target_position, initial_position=full_seed)

        self._last_solution = np.array(full[1:1 + NUM_ARM_JOINTS])
        return self._last_solution

    def forward_kinematics(self, arm_angles):
        full = np.zeros(len(self.chain.links))
        full[1:1 + NUM_ARM_JOINTS] = arm_angles
        fk = self.chain.forward_kinematics(full)
        return fk[:3, 3], fk[:3, :3]

    def reset(self):
        self._last_solution = None
