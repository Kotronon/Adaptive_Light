
"""Forward pose kinematics using the trained V3 model."""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent

MODEL_FILE = ROOT / "arm_kinematics_v3.json"

data = json.loads(MODEL_FILE.read_text())

if data.get("coordinate_frame") != "base_marker_20":
    raise ValueError("Invalid V3 coordinate frame")

POWERS = np.asarray(data["powers"])

ANGLE_MIN = np.asarray(data["angle_min"])
ANGLE_MAX = np.asarray(data["angle_max"])

ANGLE_CENTER = data["angle_center"]
ANGLE_SCALE = data["angle_scale"]

POSITION_COEF = np.asarray(
    data["position_model"]["coefficients"]
)

POSITION_INTERCEPT = np.asarray(
    data["position_model"]["intercept"]
)

ROTATION_COEF = np.asarray(
    data["rotation_model"]["coefficients"]
)

ROTATION_INTERCEPT = np.asarray(
    data["rotation_model"]["intercept"]
)


def project_to_rotation(matrix):

    matrix = np.asarray(matrix).reshape(3, 3)

    u, _, vt = np.linalg.svd(matrix)

    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vt)

    return u @ correction @ vt


def forward_pose(servo_angles):

    angles = np.asarray(
        servo_angles[:5],
        dtype=float
    )

    if angles.shape != (5,):
        raise ValueError("Expected five servo angles")

    if not np.all(np.isfinite(angles)):
        raise ValueError("Invalid servo angles")

    if np.any(angles < ANGLE_MIN):
        raise ValueError("Below calibrated limits")

    if np.any(angles > ANGLE_MAX):
        raise ValueError("Above calibrated limits")

    normalized = (
        angles - ANGLE_CENTER
    ) / ANGLE_SCALE

    features = np.prod(
        normalized[None, :] ** POWERS,
        axis=1
    )

    position = (
        POSITION_INTERCEPT
        + features @ POSITION_COEF
    )

    rotation_raw = (
        ROTATION_INTERCEPT
        + features @ ROTATION_COEF
    ).reshape(3, 3)

    rotation = project_to_rotation(rotation_raw)

    return position, rotation


if __name__ == "__main__":

    angles = [90, 90, 90, 90, 90, 73]

    position, rotation = forward_pose(angles)

    print("Servo angles:", angles)
    print("Position [cm]:", position * 100)
    print("Rotation:")
    print(rotation)

    print("Rotation determinant:",
          np.linalg.det(rotation))
