#!/usr/bin/env python3
"""Check the Gazebo OpenArm model against IK constants and upstream OpenArm v2.0.

Run:
    source /opt/ros/humble/setup.bash
    source install/setup.bash
    python3 scripts/smoke_test_openarm_model.py
"""
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ik_solver import (
    LEFT_OPENARM_JOINT_AXES,
    LEFT_OPENARM_JOINT_ORIGINS,
    RIGHT_OPENARM_JOINT_AXES,
    RIGHT_OPENARM_JOINT_ORIGINS,
)
from openarm_common import LEFT_JOINT_LIMITS, RIGHT_JOINT_LIMITS


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_XACRO = REPO_ROOT / "gazebo_openarm" / "urdf" / "openarm_dual_arm_gazebo.urdf.xacro"
UPSTREAM_URDF = Path("/home/ang/openarm_ws/src/openarm_description/output.urdf")
EXPECTED_MOUNT_Y = {"left": 0.031, "right": -0.031}
EXPECTED_LEFT_VISUAL_SCALES = {
    "base_link": "1 -1 1",
    "link1": "1 -1 1",
    "link2": "1 -1 1",
    "link3": "1 1 1",
    "link4": "1 1 1",
    "link5": "1 -1 1",
    "link6": "1 -1 1",
}


def _expand_project_xacro():
    with tempfile.NamedTemporaryFile("w+", suffix=".urdf") as f:
        subprocess.check_call(["xacro", str(PROJECT_XACRO)], stdout=f)
        f.seek(0)
        return ET.fromstring(f.read())


def _parse_vec(text):
    return np.array([float(v) for v in text.split()], dtype=float)


def _joint(root, name):
    joint = root.find(f"joint[@name='{name}']")
    assert joint is not None, f"missing joint {name}"
    return joint


def _joint_meta(root, side, idx):
    joint = _joint(root, f"openarm_{side}_joint{idx}")
    origin = _parse_vec(joint.find("origin").attrib["xyz"])
    axis = _parse_vec(joint.find("axis").attrib["xyz"])
    limit_xml = joint.find("limit")
    limits = np.array([float(limit_xml.attrib["lower"]), float(limit_xml.attrib["upper"])], dtype=float)
    return origin, axis, limits


def _assert_arm_matches_constants(root, side, origins, axes, limits):
    for idx in range(1, 8):
        origin, axis, joint_limits = _joint_meta(root, side, idx)
        assert np.allclose(origin, origins[idx - 1]), f"{side} joint{idx} origin mismatch: {origin}"
        assert np.allclose(axis, axes[idx - 1]), f"{side} joint{idx} axis mismatch: {axis}"
        assert np.allclose(joint_limits, limits[idx - 1]), f"{side} joint{idx} limits mismatch: {joint_limits}"


def _assert_matches_upstream(project_root):
    if not UPSTREAM_URDF.exists():
        print(f"[OpenArm upstream] skipped; {UPSTREAM_URDF} not found")
        return
    upstream_root = ET.parse(UPSTREAM_URDF).getroot()
    for side in ("left", "right"):
        for idx in range(1, 8):
            got = _joint_meta(project_root, side, idx)
            expected = _joint_meta(upstream_root, side, idx)
            for label, a, b in zip(("origin", "axis", "limit"), got, expected):
                assert np.allclose(a, b), f"{side} joint{idx} {label} differs from upstream: {a} vs {b}"

        project_mount = _joint(project_root, f"{side}_arm_mount_joint")
        y = _parse_vec(project_mount.find("origin").attrib["xyz"])[1]
        assert abs(y - EXPECTED_MOUNT_Y[side]) < 1e-9, f"{side} mount y={y}, expected {EXPECTED_MOUNT_Y[side]}"


def _assert_left_visual_reflection(root):
    for link_name, expected in EXPECTED_LEFT_VISUAL_SCALES.items():
        link = root.find(f"link[@name='openarm_left_{link_name}']")
        assert link is not None, f"missing openarm_left_{link_name}"
        mesh = link.find("visual/geometry/mesh")
        assert mesh is not None, f"missing visual mesh for openarm_left_{link_name}"
        assert mesh.attrib.get("scale") == expected, (
            f"openarm_left_{link_name} visual scale {mesh.attrib.get('scale')} != {expected}"
        )


def _assert_collision_scales_are_positive(root):
    for mesh in root.findall(".//collision/geometry/mesh"):
        scale = mesh.attrib.get("scale")
        if scale is None:
            continue
        values = _parse_vec(scale)
        assert np.all(values > 0), f"Gazebo/DART cannot load non-positive collision mesh scale {scale}"


def main():
    root = _expand_project_xacro()
    _assert_arm_matches_constants(root, "right", RIGHT_OPENARM_JOINT_ORIGINS, RIGHT_OPENARM_JOINT_AXES, RIGHT_JOINT_LIMITS)
    _assert_arm_matches_constants(root, "left", LEFT_OPENARM_JOINT_ORIGINS, LEFT_OPENARM_JOINT_AXES, LEFT_JOINT_LIMITS)
    _assert_matches_upstream(root)
    _assert_left_visual_reflection(root)
    _assert_collision_scales_are_positive(root)
    print("OpenArm Gazebo model matches upstream joint geometry and IK constants.")


if __name__ == "__main__":
    main()
