"""pose_lib — tiny shared pose helpers for the clip/rig stages.

Extracted from avatarforge/scripts/build-body-engine.py so the geometry rig
(build-canonical.py) and the clip baker (bake_clips.py) share one
implementation without depending on the avatarforge body/garment engine.
"""
import os

import bpy
from mathutils import Matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIXAMO_DIR = os.path.join(ROOT, "assets", "mixamo")


def reset_pose(arm):
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)


def global_rot(pb, rotations):
    """Set a pose bone's rotation from a list of (global_axis, radians)."""
    rest = pb.bone.matrix_local.to_3x3()
    m = Matrix.Identity(3)
    for axis, angle in rotations:
        m = Matrix.Rotation(angle, 3, axis) @ m
    local = rest.inverted() @ m @ rest
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = local.to_quaternion()
