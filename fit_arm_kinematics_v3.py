
"""
Fit Braccio forward kinematics V3.

Input:
    Five servo angles

Output:
    Marker 22 position in base coordinates
    Marker 22 orientation in base coordinates

Validation:
    Leave-one-group-out cross-validation
    Position error in mm
    Orientation error in degrees
    Individual marker-axis errors in degrees
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut

from marker_base_frame import point_in_base_frame
from robot_kinematics import (
    forward_kinematics,
    data as model_v2
)
from workspace import load_workspace


ROOT = Path(__file__).resolve().parent

INPUT = ROOT / model_v2["input"]
OUTPUT = ROOT / "arm_kinematics_v3.json"
PLOT_FILE = ROOT / "arm_kinematics_v3_errors.png"

HOME = [90, 90, 90, 90, 90, 73]

ANGLE_CENTER = 90.0
ANGLE_SCALE = 30.0

ALPHA_POSITION = 0.1
ALPHA_ROTATION = 0.1

MAX_STD_MM = 30.0
MIN_MEASUREMENTS = 10


def project_to_rotation(matrix):
    """Project a matrix onto SO(3)."""

    matrix = np.asarray(matrix).reshape(3, 3)

    u, _, vt = np.linalg.svd(matrix)

    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vt)

    return u @ correction @ vt


def rotation_error_deg(predicted, measured):

    relative = predicted.T @ measured

    cosine = (np.trace(relative) - 1.0) / 2.0

    return float(
        np.degrees(
            np.arccos(np.clip(cosine, -1.0, 1.0))
        )
    )


def axis_errors_deg(predicted, measured):

    # Each column represents one marker axis.
    cosines = np.sum(predicted * measured, axis=0)

    return np.degrees(
        np.arccos(
            np.clip(cosines, -1.0, 1.0)
        )
    )


def get_board_to_base_rotation(base_reference):
    """
    Recover the rotation from the existing coordinate
    transformation instead of assuming marker axes.
    """

    origin = np.asarray(
        point_in_base_frame(
            np.zeros(3), base_reference
        ),
        dtype=float
    )

    columns = []

    for axis in np.eye(3):

        transformed = np.asarray(
            point_in_base_frame(
                axis, base_reference
            ),
            dtype=float
        )

        columns.append(transformed - origin)

    rotation = np.column_stack(columns)

    if not np.allclose(
        rotation.T @ rotation,
        np.eye(3),
        atol=1e-5
    ):
        raise RuntimeError(
            "Base transformation is not orthonormal"
        )

    if not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-5
    ):
        raise RuntimeError(
            "Base transformation is not a proper rotation"
        )

    return rotation


def load_samples():

    raw = INPUT.read_bytes()

    input_hash = hashlib.sha256(raw).hexdigest()

    if input_hash != model_v2.get("input_sha256"):
        raise RuntimeError(
            "Calibration data does not match V2 model"
        )

    calibration = json.loads(raw)

    workspace = load_workspace()

    base_reference = calibration["samples"][0]["world_poses"]["base"]


    excluded = set(
        model_v2.get("excluded_pose_indices", [])
    )

    angles = []
    positions = []
    rotations = []
    indices = []
    skipped = []

    for sample in calibration["samples"]:

        index = sample["pose_index"]

        if index in excluded:
            skipped.append(index)
            continue

        pose = sample["world_poses"].get("gripper_light")
        base_pose = sample["world_poses"].get("base")

        if pose is None or base_pose is None:
            skipped.append(index)
            continue


        std_mm = (
            np.linalg.norm(pose["std_m"]) * 1000
        )

        if (
            not np.isfinite(std_mm)
            or std_mm > MAX_STD_MM
            or pose["num_measurements"] < MIN_MEASUREMENTS
        ):
            skipped.append(index)
            continue

        servo_angles = np.asarray(
            sample["servo_angles"],
            dtype=float
        )

        position_board = np.asarray(
            pose["position_m"],
            dtype=float
        )

        rotation_board = np.asarray(
            pose["rotation"],
            dtype=float
        )

        if (
            servo_angles.shape != (6,)
            or servo_angles[5] != 73
            or position_board.shape != (3,)
            or rotation_board.shape != (3, 3)
            or not np.all(np.isfinite(servo_angles))
            or not np.all(np.isfinite(position_board))
            or not np.all(np.isfinite(rotation_board))
        ):
            skipped.append(index)
            continue

        if (
            not np.allclose(
                rotation_board.T @ rotation_board,
                np.eye(3),
                atol=1e-3
            )
            or not np.isclose(
                np.linalg.det(rotation_board),
                1.0,
                atol=1e-3
            )
        ):
            skipped.append(index)
            continue

       # Calibration data already in marker 20 frame
    # Use exactly the same base frame as V2
               # Transform from board frame to marker 20 frame
        position_base = np.asarray(
            point_in_base_frame(
                position_board,
                base_pose
            ),
            dtype=float
        )

        base_rotation = np.asarray(
            base_pose["rotation"],
            dtype=float
        )

        rotation_base = project_to_rotation(
            base_rotation.T @ rotation_board
        )

        angles.append(servo_angles[:5])
        positions.append(position_base)
        rotations.append(rotation_base)
        indices.append(index)

    return (
        np.asarray(angles),
        np.asarray(positions),
        np.asarray(rotations),
        np.asarray(indices),
        skipped,
        input_hash,
        base_reference
    )


def metrics(errors):

    errors = np.asarray(errors)

    return {
        "mean": float(errors.mean()),
        "median": float(np.median(errors)),
        "rmse": float(
            np.sqrt(np.mean(errors**2))
        ),
        "p90": float(
            np.percentile(errors, 90)
        ),
        "max": float(errors.max())
    }


def serialize_model(model):

    return {
        "coefficients": model.coef_.T.tolist(),
        "intercept": model.intercept_.tolist()
    }


def plot_errors(
    indices,
    position_errors,
    rotation_errors,
    direction_errors
):

    fig, axes = plt.subplots(
        3, 1,
        figsize=(14, 11),
        sharex=True
    )

    axes[0].bar(
        indices,
        position_errors
    )

    axes[0].set_ylabel("Position error [mm]")
    axes[0].set_title("Position validation")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(
        indices,
        rotation_errors
    )

    axes[1].set_ylabel("Rotation error [deg]")
    axes[1].set_title("Full orientation validation")
    axes[1].grid(axis="y", alpha=0.25)

    for i, label in enumerate(["X", "Y", "Z"]):

        axes[2].plot(
            indices,
            direction_errors[:, i],
            marker=".",
            label=f"Marker {label} axis"
        )

    axes[2].set_ylabel("Direction error [deg]")
    axes[2].set_xlabel("Calibration pose index")
    axes[2].set_title("Individual marker-axis validation")
    axes[2].legend()
    axes[2].grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        PLOT_FILE,
        dpi=200
    )

    plt.close(fig)


def main():

    if model_v2.get("coordinate_frame") != "base_marker_20":
        raise RuntimeError(
            "V2 must use marker 20 base coordinates"
        )

    (
        angles,
        positions,
        rotations,
        indices,
        skipped,
        input_hash,
        base_reference
    ) = load_samples()

    print("Samples:", len(angles))
    print("Excluded poses:", skipped)

    if len(angles) < 25:
        raise RuntimeError(
            "Too few valid calibration poses"
        )

    normalized = (
        angles - ANGLE_CENTER
    ) / ANGLE_SCALE

    poly = PolynomialFeatures(
        degree=2,
        include_bias=False
    )

    features = poly.fit_transform(
        normalized
    )

    flat_rotations = rotations.reshape(-1, 9)

    # Identical servo configurations belong
    # to the same validation group.
    _, groups = np.unique(
        angles,
        axis=0,
        return_inverse=True
    )

    groups = groups.ravel()

    predicted_positions = np.zeros_like(
        positions
    )

    predicted_rotations = np.zeros_like(
        rotations
    )

    cv = LeaveOneGroupOut()

    for train, test in cv.split(
        features,
        positions,
        groups
    ):

        position_model = Ridge(
            alpha=ALPHA_POSITION
        )

        rotation_model = Ridge(
            alpha=ALPHA_ROTATION
        )

        position_model.fit(
            features[train],
            positions[train]
        )

        rotation_model.fit(
            features[train],
            flat_rotations[train]
        )

        predicted_positions[test] = (
            position_model.predict(
                features[test]
            )
        )

        raw_rotations = rotation_model.predict(
            features[test]
        )

        for index, raw_rotation in zip(
            test, raw_rotations
        ):

            predicted_rotations[index] = (
                project_to_rotation(raw_rotation)
            )

    position_errors = (
        np.linalg.norm(
            predicted_positions - positions,
            axis=1
        ) * 1000
    )

    rotation_errors = np.asarray([
        rotation_error_deg(predicted, measured)
        for predicted, measured in zip(
            predicted_rotations,
            rotations
        )
    ])

    direction_errors = np.asarray([
        axis_errors_deg(predicted, measured)
        for predicted, measured in zip(
            predicted_rotations,
            rotations
        )
    ])

    validation = {
        "position_mm": metrics(position_errors),

        "orientation_deg": metrics(rotation_errors),

        "marker_axis_x_deg": metrics(
            direction_errors[:, 0]
        ),

        "marker_axis_y_deg": metrics(
            direction_errors[:, 1]
        ),

        "marker_axis_z_deg": metrics(
            direction_errors[:, 2]
        )
    }

    print("\n--- VALIDATION RESULTS ---")

    print(
        json.dumps(
            validation,
            indent=2
        )
    )

    # Final models trained on all valid samples.
    position_model = Ridge(
        alpha=ALPHA_POSITION
    )

    rotation_model = Ridge(
        alpha=ALPHA_ROTATION
    )

    position_model.fit(
        features,
        positions
    )

    rotation_model.fit(
        features,
        flat_rotations
    )

    # Verify compatibility with existing V2.
    home_features = poly.transform(
        (
            np.asarray(HOME[:5]).reshape(1, -1)
            - ANGLE_CENTER
        ) / ANGLE_SCALE
    )

    home_v3 = position_model.predict(
        home_features
    )[0]

    home_v2 = np.asarray(
        forward_kinematics(HOME)
    )

    home_difference_mm = float(
        np.linalg.norm(home_v3 - home_v2) * 1000
    )

    # Also compare the models throughout the
    # measured calibration configurations.
    v2_positions = np.asarray([
        forward_kinematics(
            q.tolist() + [73]
        )
        for q in angles
    ])

    v3_positions = position_model.predict(
        features
    )

    consistency_errors = (
        np.linalg.norm(
            v2_positions - v3_positions,
            axis=1
        ) * 1000
    )

    print("\n--- COORDINATE CONSISTENCY ---")

    print(
        "V2 Home [cm]:",
        np.round(home_v2 * 100, 2)
    )

    print(
        "V3 Home [cm]:",
        np.round(home_v3 * 100, 2)
    )

    print(
        f"Home difference: "
        f"{home_difference_mm:.2f} mm"
    )

    print(
        f"Maximum V2/V3 difference: "
        f"{consistency_errors.max():.2f} mm"
    )

    if (
        home_difference_mm > 10
        or consistency_errors.max() > 10
    ):
        print(
            "WARNING: V2 and V3 are not consistent. "
            "Check the base reference and training filters."
        )

    result = {
        "version": 3,

        "coordinate_frame": "base_marker_20",

        "rotation_convention":
            "marker_22_to_base_marker_20",

        "input": INPUT.name,

        "input_sha256": input_hash,

        "sample_count": len(angles),

        "excluded_pose_indices": skipped,

        "base_reference_board_frame": base_reference,

        "angle_center": ANGLE_CENTER,

        "angle_scale": ANGLE_SCALE,

        "angle_min": angles.min(axis=0).tolist(),

        "angle_max": angles.max(axis=0).tolist(),

        "powers": poly.powers_.tolist(),

        "position_model": {
            "alpha": ALPHA_POSITION,
            **serialize_model(position_model)
        },

        "rotation_model": {
            "alpha": ALPHA_ROTATION,
            **serialize_model(rotation_model)
        },

        "validation": validation,

        "v2_consistency": {
            "home_difference_mm":
                home_difference_mm,
            "all_pose_differences_mm":
                metrics(consistency_errors)
        },

        # Unknown until physically calibrated.
        "pointing_axis_marker": None,

        "light_origin_offset_marker_m": None,

        "inverse_kinematics_safe": False,

        "per_pose_errors": [
            {
                "pose_index": int(index),
                "position_error_mm": float(pe),
                "rotation_error_deg": float(re),
                "axis_errors_deg": ae.tolist()
            }
            for index, pe, re, ae in zip(
                indices,
                position_errors,
                rotation_errors,
                direction_errors
            )
        ]
    }

    OUTPUT.write_text(
        json.dumps(result, indent=2)
    )

    plot_errors(
        indices,
        position_errors,
        rotation_errors,
        direction_errors
    )

    print("\nSaved:", OUTPUT)
    print("Saved:", PLOT_FILE)


if __name__ == "__main__":
    main()
