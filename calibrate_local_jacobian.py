
"""
Calculate a local measured Jacobian for pointing control.

Expected calibration:
    HOME
    HOME +/- 5 degrees for each joint

Uses actual marker measurements, not V3 predictions.
No hardware movement commands.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from marker_base_frame import point_in_base_frame


ROOT = Path(__file__).resolve().parent

INPUT = ROOT / "arm_marker_calibration_local.json"
AXIS_FILE = ROOT / "pointing_axis_calibration.json"
OUTPUT = ROOT / "local_jacobian.json"

HOME = np.array([90, 90, 90, 90, 90, 73])

STEP_DEG = 5

MAX_STD_MM = 15.0
MIN_MEASUREMENTS = 10

# Preliminary local validity range.
LOCAL_RADIUS_DEG = 10.0


def normalize(vector):

    vector = np.asarray(vector, dtype=float)

    norm = np.linalg.norm(vector)

    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("Invalid direction")

    return vector / norm


def average_rotation(rotations):

    u, _, vt = np.linalg.svd(
        np.mean(rotations, axis=0)
    )

    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vt)

    return u @ correction @ vt


def calibration_poses():

    poses = [HOME.copy().tolist()]

    for joint in range(5):

        minus = HOME.copy()
        plus = HOME.copy()

        minus[joint] -= STEP_DEG
        plus[joint] += STEP_DEG

        poses.append(minus.tolist())
        poses.append(plus.tolist())

    return poses


def load_measurements():

    axis_data = json.loads(
        AXIS_FILE.read_text()
    )

    if axis_data.get("marker_id") != 22:
        raise ValueError("Wrong pointing marker")

    if not axis_data["validation"]["axis_consistent"]:
        raise RuntimeError(
            "Pointing axis calibration inconsistent"
        )

    axis = normalize(
        axis_data["pointing_axis_marker"]
    )

    offset = np.asarray(
        axis_data["pointing_line_offset_marker_m"],
        dtype=float
    )

    calibration = json.loads(
        INPUT.read_text()
    )

    measurements = {}

    for sample in calibration["samples"]:

        gripper = sample["world_poses"].get(
            "gripper_light"
        )

        base = sample["world_poses"].get("base")

        if gripper is None or base is None:
            continue

        std_mm = (
            np.linalg.norm(gripper["std_m"]) * 1000
        )

        if (
            not np.isfinite(std_mm)
            or std_mm > MAX_STD_MM
            or gripper["num_measurements"]
            < MIN_MEASUREMENTS
        ):
            continue

        angles = tuple(sample["servo_angles"])

        position = point_in_base_frame(
            gripper["position_m"],
            base
        )

        rotation = (
            np.asarray(base["rotation"]).T
            @ np.asarray(gripper["rotation"])
        )

        if not np.allclose(
            rotation.T @ rotation,
            np.eye(3),
            atol=1e-3
        ):
            continue

        if not np.isclose(
            np.linalg.det(rotation), 1.0, atol=1e-3
        ):
            continue

        measurements.setdefault(angles, []).append(
            (position, rotation)
        )

    averaged = {}

    for angles, observations in measurements.items():

        position = np.mean(
            [x[0] for x in observations],
            axis=0
        )

        rotation = average_rotation(
            [x[1] for x in observations]
        )

        line_point = position + rotation @ offset

        direction = normalize(rotation @ axis)

        averaged[angles] = {
            "position": position,
            "rotation": rotation,
            "line_point": line_point,
            "direction": direction
        }

    return averaged


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--list",
        action="store_true"
    )

    args = parser.parse_args()

    poses = calibration_poses()

    print("\nRequired calibration poses:")

    for i, pose in enumerate(poses):
        print(i, pose)

    if args.list:
        return

    measurements = load_measurements()

    missing = [
        pose for pose in poses
        if tuple(pose) not in measurements
    ]

    if missing:

        print("\nMissing valid measurements:")

        for pose in missing:
            print(pose)

        raise RuntimeError(
            "Local calibration incomplete"
        )

    reference = measurements[tuple(HOME)]

    # Position Jacobian: meters per degree.
    J_position = np.zeros((3, 5))

    # Pointing line Jacobian: meters per degree.
    J_line = np.zeros((3, 5))

    # Unit direction Jacobian: per degree.
    J_direction = np.zeros((3, 5))

    for joint in range(5):

        minus = HOME.copy()
        plus = HOME.copy()

        minus[joint] -= STEP_DEG
        plus[joint] += STEP_DEG

        a = measurements[tuple(minus)]
        b = measurements[tuple(plus)]

        J_position[:, joint] = (
            b["position"] - a["position"]
        ) / (2 * STEP_DEG)

        J_line[:, joint] = (
            b["line_point"] - a["line_point"]
        ) / (2 * STEP_DEG)

        J_direction[:, joint] = (
            b["direction"] - a["direction"]
        ) / (2 * STEP_DEG)

    singular_values = np.linalg.svd(
        J_direction,
        compute_uv=False
    )

    print("\nPosition Jacobian [m/deg]:")
    print(J_position)

    print("\nDirection Jacobian [1/deg]:")
    print(J_direction)

    print("\nJoint direction sensitivity:")

    for joint in range(5):

        sensitivity = np.degrees(
            np.linalg.norm(J_direction[:, joint])
        )

        print(
            f"Joint {joint + 1}: "
            f"{sensitivity:.3f} deg/deg"
        )

    print("\nSingular values:", singular_values)

    result = {
        "coordinate_frame": "base_marker_20",

        "reference_angles": HOME.tolist(),

        "reference_position_m":
            reference["position"].tolist(),

        "reference_line_point_m":
            reference["line_point"].tolist(),

        "reference_direction":
            reference["direction"].tolist(),

        "step_deg": STEP_DEG,

        "local_radius_deg": LOCAL_RADIUS_DEG,

        "position_jacobian_m_per_deg":
            J_position.tolist(),

        "line_jacobian_m_per_deg":
            J_line.tolist(),

        "direction_jacobian_per_deg":
            J_direction.tolist(),

        "direction_singular_values":
            singular_values.tolist(),

        "axis_calibration_sha256":
            hashlib.sha256(
                AXIS_FILE.read_bytes()
            ).hexdigest(),

        "inverse_kinematics_safe": False
    }

    OUTPUT.write_text(
        json.dumps(result, indent=2)
    )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
