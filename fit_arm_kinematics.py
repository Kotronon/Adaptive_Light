"""
Fit a calibrated servo-angle to gripper-world-position model.

This initial implementation learns the 3D gripper position from measured
calibration poses. It is not yet a closed-form inverse kinematic model.
"""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "arm_marker_calibration_mixed.json"
OUTPUT = ROOT / "arm_kinematics.json"


def load_samples():
    data = json.loads(INPUT.read_text(encoding="utf-8"))

    angles = []
    targets = []

    for sample in data["samples"]:
        poses = sample["world_poses"]
        if "gripper_light" not in poses:
            continue

        angles.append(sample["servo_angles"][:5])
        targets.append(poses["gripper_light"]["position_m"])

    return np.asarray(angles, dtype=np.float64), np.asarray(targets, dtype=np.float64)


def fit_linear_model(angles, targets):
    X = np.column_stack([
        np.ones(len(angles)),
        angles,
        angles ** 2,
    ])

    coefficients, residuals, rank, singular_values = np.linalg.lstsq(
        X,
        targets,
        rcond=None,
    )

    return {
        "type": "quadratic_linear",
        "coefficients": coefficients.tolist(),
        "rank": int(rank),
        "residual_sum": residuals.tolist() if len(residuals) else [],
    }


def predict(model, angles):
    angles = np.asarray(angles, dtype=np.float64)
    features = np.column_stack([
        np.ones(len(angles) if angles.ndim > 1 else 1),
        angles,
        angles ** 2,
    ])

    coefficients = np.asarray(model["coefficients"])
    return features @ coefficients


def leave_one_out(angles, targets):
    errors = []

    for held in range(len(angles)):
        train = np.arange(len(angles)) != held

        X = np.column_stack([
            np.ones(train.sum()),
            angles[train],
            angles[train] ** 2,
        ])
        coefficients, _, _, _ = np.linalg.lstsq(
            X,
            targets[train],
            rcond=None,
        )

        features = np.concatenate([
            [1.0],
            angles[held],
            angles[held] ** 2,
        ])
        predicted = features @ coefficients
        errors.append(
            np.linalg.norm(predicted - targets[held])
        )

    return np.asarray(errors)


def main():
    angles, targets = load_samples()

    if len(angles) < 5:
        raise RuntimeError("At least five calibration poses are required")

    model = fit_linear_model(angles, targets)

    predictions = predict(model, angles)
    training_errors = np.linalg.norm(predictions - targets, axis=1)
    leave_one_out_errors = leave_one_out(angles, targets)

    inverse_kinematics_safe = (
        leave_one_out_errors.mean() <= 0.020
        and leave_one_out_errors.max() <= 0.080
    )

    data = {
        "sample_count": len(angles),
        "input": "arm_marker_calibration_mixed.json",
        "model": model,
        "training_error": {
            "mean_error_m": float(training_errors.mean()),
            "max_error_m": float(training_errors.max()),
            "mean_error_mm": float(training_errors.mean() * 1000),
            "max_error_mm": float(training_errors.max() * 1000),
        },
        "leave_one_out": {
            "mean_error_m": float(leave_one_out_errors.mean()),
            "max_error_m": float(leave_one_out_errors.max()),
            "mean_error_mm": float(leave_one_out_errors.mean() * 1000),
            "max_error_mm": float(leave_one_out_errors.max() * 1000),
        },
        "inverse_kinematics_safe": bool(inverse_kinematics_safe),
        "safety_thresholds": {
            "mean_leave_one_out_max_m": 0.020,
            "max_leave_one_out_max_m": 0.080,
        },
    }

    OUTPUT.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("Training error:")
    print(json.dumps(data["training_error"], indent=2))
    print("Leave-one-out error:")
    print(json.dumps(data["leave_one_out"], indent=2))
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
