"""Live MediaPipe pose-world landmarks -> OpenArm Gazebo forward-position control."""

import numpy as np

from ik_solver import OpenArmIK
from openarm_common import JOINT_VELOCITY_LIMITS, clip_to_limits, joint_limits_for_side
from pose_constants import LANDMARK
from retarget import (
    ARM_BETA,
    ARM_MIN_CUTOFF,
    ROOT_BETA,
    ROOT_MIN_CUTOFF,
    Retargeter,
    compute_body_frame,
    openarm_body_to_robot_for_side,
    to_body_frame,
)
from smoothing import VectorOneEuroFilter

OPENARM_ARM_LENGTH = 0.455
OPENARM_ANCHOR = np.array([0.0, 0.0, 0.0])


class OpenArmLiveController:
    """Online equivalent of retarget.run_pipeline for one frame at a time."""

    def __init__(self, fps, n_calib_frames=10, side="right"):
        side = side.lower()
        self.root_filter = VectorOneEuroFilter(12, fps, min_cutoff=ROOT_MIN_CUTOFF, beta=ROOT_BETA)
        self.arm_filter = VectorOneEuroFilter(9, fps, min_cutoff=ARM_MIN_CUTOFF, beta=ARM_BETA)
        self.retargeter = Retargeter(
            robot_arm_length=OPENARM_ARM_LENGTH,
            robot_anchor=OPENARM_ANCHOR,
            body_to_robot=openarm_body_to_robot_for_side(side),
        )
        self.ik = OpenArmIK(side=side)
        self.joint_limits = joint_limits_for_side(side)
        self.side = side.upper()
        self.side_label = side
        self.n_calib_frames = max(1, int(n_calib_frames))
        self.calib_frames = []
        self.last_world_lm = None
        self.last_q = None

    def process(self, world_lm):
        if world_lm is not None:
            self.last_world_lm = world_lm
        elif self.last_world_lm is None:
            return None, "no pose"
        else:
            world_lm = self.last_world_lm

        root = np.concatenate([
            world_lm[LANDMARK["LEFT_SHOULDER"], :3],
            world_lm[LANDMARK["RIGHT_SHOULDER"], :3],
            world_lm[LANDMARK["LEFT_HIP"], :3],
            world_lm[LANDMARK["RIGHT_HIP"], :3],
        ])
        if not np.isfinite(root).all():
            return self.last_q, "holding"

        l_sh, r_sh, l_hip, r_hip = self.root_filter.filter(root).reshape(4, 3)
        origin, body_R = compute_body_frame(l_sh, r_sh, l_hip, r_hip)

        S = to_body_frame(world_lm[LANDMARK[f"{self.side}_SHOULDER"], :3], origin, body_R)
        E = to_body_frame(world_lm[LANDMARK[f"{self.side}_ELBOW"], :3], origin, body_R)
        W = to_body_frame(world_lm[LANDMARK[f"{self.side}_WRIST"], :3], origin, body_R)
        if not np.isfinite(np.concatenate([S, E, W])).all():
            return self.last_q, "holding"

        S, E, W = self.arm_filter.filter(np.concatenate([S, E, W])).reshape(3, 3)
        if self.retargeter.scale is None:
            self.calib_frames.append((S, E, W))
            if len(self.calib_frames) < self.n_calib_frames:
                return self.last_q, f"calibrating {len(self.calib_frames)}/{self.n_calib_frames}"
            self.retargeter.calibrate(self.calib_frames)

        try:
            pose_target = self.retargeter.frame_to_pose_target(S, E, W)
            q = self.ik.solve_pose_likeness(pose_target)
        except ValueError:
            return self.last_q, "holding"

        q, _ = clip_to_limits(np.asarray([q], dtype=float), self.joint_limits)
        self.last_q = q[0]
        return self.last_q, "tracking"


class GazeboForwardPositionPublisher:
    def __init__(self, side="right", wait_time=5.0, queue_depth=1):
        import rclpy
        from std_msgs.msg import Float64MultiArray

        self.rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node(f"pose2arm_live_{side}_forward_demo")
        topic = f"/{side}_forward_position_controller/commands"
        self.pub = self.node.create_publisher(Float64MultiArray, topic, int(queue_depth))
        self.joint_velocity_limits = JOINT_VELOCITY_LIMITS
        self._last_q = None
        deadline = self.node.get_clock().now() + self._duration(wait_time)
        while self.pub.get_subscription_count() == 0 and self.node.get_clock().now() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        if self.pub.get_subscription_count() == 0:
            self.node.get_logger().warn(f"no subscribers on {topic}; continuing anyway")

    @staticmethod
    def _duration(seconds):
        from rclpy.duration import Duration
        return Duration(seconds=float(seconds))

    def _clamp_velocity(self, q, dt):
        q = np.asarray(q, dtype=float)
        if self._last_q is None:
            self._last_q = q
            return q
        max_delta = self.joint_velocity_limits * max(float(dt), 1e-6)
        q_limited = self._last_q + np.clip(q - self._last_q, -max_delta, max_delta)
        self._last_q = q_limited
        return q_limited

    def publish(self, q, dt):
        from std_msgs.msg import Float64MultiArray

        q = self._clamp_velocity(q, dt)
        msg = Float64MultiArray()
        msg.data = [float(v) for v in q]
        self.pub.publish(msg)

    def spin_once(self):
        if self.rclpy.ok():
            self.rclpy.spin_once(self.node, timeout_sec=0.0)

    def close(self):
        if self.rclpy.ok():
            self.node.destroy_node()
