"""
Constrained inverse kinematics using the measured Braccio calibration model.

The current method searches allowed servo combinations and compares predicted
gripper positions. It is intentionally conservative until the calibration
covers enough 3D poses for a geometric model.
"""

import itertools
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "arm_kinematics.json"
CALIBRATION_FILE = ROOT / "arm_marker_calibration_filtered.json"

SERVO_LIMITS = [
    (0, 180),
    (15, 165),
    (15, 165),
    (15, 165),
    (15, 165),
    (10, 73),
]


def load_model():
    data = json.loads(MODEL_FILE.read_text(encoding="utf-8"))
    return np.asarray(data["model"]["coefficients"])


def predict_world(coefficients, servo_angles):
    angles = np.asarray(servo_angles[:5], dtype=np.float64)
    features = np.concatenate([[1.0], angles, angles ** 2])
    return features @ coefficients


def measured_workspace():
    data = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
    points = []

    for sample in data["samples"]:
        poses = sample["world_poses"]
        if "gripper_light" not in poses:
            continue
        points.append(poses["gripper_light"]["position_m"])

    points = np.asarray(points)
    margin = 0.02
    return (
        points.min(axis=0) - margin,
        points.max(axis=0) + margin,
    )


def solve_inverse(target_world, step=5, gripper_angle=73):
    coefficients = load_model()
    workspace_min, workspace_max = measured_workspace()
    target_world = np.asarray(target_world, dtype=np.float64)

    if np.any(target_world < workspace_min) or np.any(target_world > workspace_max):
        return None, {
            "reason": "target outside measured workspace",
            "workspace_min": workspace_min.tolist(),
            "workspace_max": workspace_max.tolist(),
        }

    base_values = (75, 90, 105)
    shoulder_values = (75, 90, 105)
    elbow_values = (75, 90, 105)
    wrist_v_values = (75, 90, 105)
    wrist_r_values = (75, 90, 105)

    best = None

    for angles in itertools.product(
        base_values,
        shoulder_values,
        elbow_values,
        wrist_v_values,
        wrist_r_values,
    ):
        predicted = predict_world(coefficients, angles)
        error = float(np.linalg.norm(predicted - target_world))

        if best is None or error < best[0]:
            best = (error, angles)

    if best is None:
        return None, {"reason": "no servo combination found"}

    error, angles = best
    result = list(angles) + [int(gripper_angle)]

    return result, {
        "error_m": error,
        "error_mm": error * 1000,
    }


def main():
    for target in (
        [0.32, 0.35, -0.42],
        [0.36, 0.40, -0.33],
        [0.20, 0.20, -0.20],
    ):
        angles, status = solve_inverse(target, step=5)
        print("target:", target)
        print("result:", angles)
        print("status:", status)


if __name__ == "__main__":
    main()
