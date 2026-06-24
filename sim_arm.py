"""Headless PyBullet visualization for the Panda arm retargeting demo.

This is a kinematic visualizer, not a dynamics-accurate controller: joint
angles are applied with resetJointState (instant pose set), not motor
control. That's the right tradeoff for "does the retargeted motion look
right", but it means this code path would need a real position/velocity
controller before driving physical hardware.
"""
import argparse

import cv2
import numpy as np
import pybullet as p
import pybullet_data

ARM_JOINT_INDICES = list(range(7))   # panda_joint1..7
FINGER_JOINT_INDICES = [9, 10]       # panda_finger_joint1/2
EE_LINK_INDEX = 9                    # panda_leftfinger frame -- see ik_solver.py for why


class PandaSim:
    def __init__(self, gui=False, gripper_opening=0.0):
        self._client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self._client)
        p.setGravity(0, 0, -9.8, physicsClientId=self._client)
        self.arm = p.loadURDF("franka_panda/panda.urdf", useFixedBase=True, physicsClientId=self._client)
        self.set_gripper(gripper_opening)

    def set_joint_angles(self, angles):
        for idx, angle in zip(ARM_JOINT_INDICES, angles):
            p.resetJointState(self.arm, idx, float(angle), physicsClientId=self._client)

    def set_gripper(self, opening):
        opening = float(np.clip(opening, 0.0, 0.04))
        for idx in FINGER_JOINT_INDICES:
            p.resetJointState(self.arm, idx, opening, physicsClientId=self._client)

    def get_ee_pose(self):
        state = p.getLinkState(self.arm, EE_LINK_INDEX, computeForwardKinematics=True,
                                physicsClientId=self._client)
        return np.array(state[4]), np.array(state[5])  # world position, world orientation (quat)

    def render_frame(self, width=640, height=480, cam_target=(0.15, 0.0, 0.25),
                      cam_distance=1.15, cam_yaw=40, cam_pitch=-12):
        view = p.computeViewMatrixFromYawPitchRoll(cam_target, cam_distance, cam_yaw, cam_pitch, 0, 2)
        proj = p.computeProjectionMatrixFOV(fov=60, aspect=width / height, nearVal=0.05, farVal=4.0)
        _, _, rgb, _, _ = p.getCameraImage(width, height, view, proj,
                                            renderer=p.ER_TINY_RENDERER,
                                            physicsClientId=self._client)
        return np.reshape(rgb, (height, width, 4))[:, :, :3].astype(np.uint8)

    def disconnect(self):
        p.disconnect(physicsClientId=self._client)


def render_video(joint_angles_npz, output_path, width=640, height=480):
    data = np.load(joint_angles_npz)
    joint_angles, fps = data["joint_angles"], float(data["fps"])

    sim = PandaSim(gui=False)
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for angles in joint_angles:
        sim.set_joint_angles(angles)
        frame_rgb = sim.render_frame(width=width, height=height)
        writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    writer.release()
    sim.disconnect()
    return len(joint_angles)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--joint-angles", required=True, help="npz with a joint_angles (T,7) array + fps")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    n_frames = render_video(args.joint_angles, args.output)
    print(f"wrote {args.output} ({n_frames} frames)")


if __name__ == "__main__":
    main()
