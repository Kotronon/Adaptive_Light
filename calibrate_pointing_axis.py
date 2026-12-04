
"""
Calibrate the actual pointing axis of the Braccio gripper
relative to ArUco marker 22.

All reference points must be measured in the same
ChArUco board frame as the selected marker poses.

No Arduino commands are sent.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent

CALIBRATION_FILE = ROOT / "arm_marker_calibration_mixed.json"
OUTPUT_FILE = ROOT / "pointing_axis_calibration.json"

MIN_POINT_DISTANCE_M = 0.10
RECOMMENDED_MEASUREMENTS = 3

MAX_POSITION_STD_MM = 15.0
MIN_MARKER_MEASUREMENTS = 10

# Preliminary diagnostic threshold.
MAX_AXIS_DEVIATION_DEG = 5.0


def normalize(vector):

    vector = np.asarray(vector, dtype=float)

    norm = np.linalg.norm(vector)

    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("Invalid direction vector")

    return vector / norm


def angle_between_deg(a, b):

    a = normalize(a)
    b = normalize(b)

    return float(
        np.degrees(
            np.arccos(
                np.clip(np.dot(a, b), -1.0, 1.0)
            )
        )
    )


def project_to_rotation(matrix):

    matrix = np.asarray(matrix, dtype=float)

    if matrix.shape != (3, 3):
        raise ValueError("Invalid rotation shape")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Invalid rotation values")

    if not np.allclose(
        matrix.T @ matrix,
        np.eye(3),
        atol=1e-3
    ):
        raise ValueError("Invalid rotation matrix")

    if not np.isclose(
        np.linalg.det(matrix), 1.0, atol=1e-3
    ):
        raise ValueError("Invalid rotation determinant")

    u, _, vt = np.linalg.svd(matrix)

    correction = np.eye(3)

    correction[2, 2] = np.linalg.det(u @ vt)

    return u @ correction @ vt


def calculate_local_axis(
    marker_position,
    marker_rotation,
    point_near,
    point_far
):

    p = np.asarray(marker_position, dtype=float)
    R = project_to_rotation(marker_rotation)

    p1 = np.asarray(point_near, dtype=float)
    p2 = np.asarray(point_far, dtype=float)

    if not all(
        x.shape == (3,) and np.all(np.isfinite(x))
        for x in (p, p1, p2)
    ):
        raise ValueError("Invalid XYZ coordinates")

    distance = np.linalg.norm(p2 - p1)

    if distance < MIN_POINT_DISTANCE_M:
        raise ValueError(
            "Reference points must be at least "
            "100 mm apart"
        )

    # Direction in ChArUco board coordinates.
    direction_board = normalize(p2 - p1)

    # Convert direction to marker 22 coordinates.
    direction_marker = normalize(
        R.T @ direction_board
    )

    # Reference point expressed in marker coordinates.
    point_marker = R.T @ (p1 - p)

    # Closest point on the pointing line to
    # the marker origin.
    line_offset_marker = (
        point_marker
        - np.dot(point_marker, direction_marker)
        * direction_marker
    )

    return {
        "direction_board": direction_board.tolist(),

        "direction_marker": direction_marker.tolist(),

        "line_offset_marker_m":
            line_offset_marker.tolist(),

        "point_distance_mm": float(distance * 1000)
    }


def read_point(prompt):

    while True:

        text = input(prompt).strip()

        try:

            values = text.replace(",", " ").split()

            point = np.asarray(
                [float(value) for value in values]
            )

            if (
                point.shape != (3,)
                or not np.all(np.isfinite(point))
            ):
                raise ValueError

            # Input in centimeters, calculations in meters.
            return point / 100.0

        except ValueError:

            print(
                "Enter three coordinates in cm, "
                "for example: 24.5 -10.2 -36.1"
            )


def summarize_measurements(measurements):

    directions = np.asarray([
        m["direction_marker"]
        for m in measurements
    ])

    mean_vector = directions.mean(axis=0)

    if np.linalg.norm(mean_vector) < 0.5:
        raise ValueError(
            "Inconsistent pointing directions. "
            "Check near/far point order."
        )

    mean_direction = normalize(mean_vector)

    deviations = np.asarray([
        angle_between_deg(d, mean_direction)
        for d in directions
    ])

    offsets = np.asarray([
        m["line_offset_marker_m"]
        for m in measurements
    ])

    mean_offset = offsets.mean(axis=0)

    # Keep offset perpendicular to the mean direction.
    mean_offset -= (
        np.dot(mean_offset, mean_direction)
        * mean_direction
    )

    offset_errors = np.linalg.norm(
        offsets - mean_offset,
        axis=1
    ) * 1000

    return {
        "pointing_axis_marker":
            mean_direction.tolist(),

        "pointing_line_offset_marker_m":
            mean_offset.tolist(),

        "validation": {

            "measurement_count": len(measurements),

            "mean_axis_deviation_deg":
                float(deviations.mean()),

            "max_axis_deviation_deg":
                float(deviations.max()),

            "per_measurement_deviation_deg":
                deviations.tolist(),

            "mean_offset_deviation_mm":
                float(offset_errors.mean()),

            "max_offset_deviation_mm":
                float(offset_errors.max()),

            "axis_consistent": bool(
                len(measurements)
                >= RECOMMENDED_MEASUREMENTS
                and deviations.max()
                <= MAX_AXIS_DEVIATION_DEG
            )
        }
    }


def save_results(measurements, source_hash):

    summary = summarize_measurements(measurements)

    result = {
        "marker_id": 22,

        "coordinate_frame": "marker_22",

        "source_sha256": source_hash,

        **summary,

        "light_origin_offset_marker_m": None,

        "inverse_kinematics_safe": False,

        "measurements": measurements
    }

    OUTPUT_FILE.write_text(
        json.dumps(result, indent=2)
    )

    print("\n--- POINTING AXIS ---")

    print(
        "Direction in marker 22:",
        np.round(
            result["pointing_axis_marker"], 4
        )
    )

    print(
        "Line offset [mm]:",
        np.round(
            np.asarray(
                result["pointing_line_offset_marker_m"]
            ) * 1000,
            2
        )
    )

    print("\n--- VALIDATION ---")

    print(
        json.dumps(
            result["validation"],
            indent=2
        )
    )

    print("\nSaved:", OUTPUT_FILE)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--calibration",
        type=Path,
        default=CALIBRATION_FILE
    )

    args = parser.parse_args()

    raw = args.calibration.read_bytes()

    source_hash = hashlib.sha256(raw).hexdigest()

    calibration = json.loads(raw)

    samples = {
        int(sample["pose_index"]): sample
        for sample in calibration["samples"]
    }

    measurements = []

    print("\n--- BRACCIO POINTING AXIS CALIBRATION ---")

    print("Source:", args.calibration)
    print("Available poses:", sorted(samples))
    print("Marker: 22")
    print("Reference point input: cm")
    print("Reference frame: ChArUco board")
    print("No robot movement commands will be sent.")

    print(
        "\nIMPORTANT: Reference points and marker pose "
        "must belong to the same physical robot pose "
        "and coordinate frame."
    )

    while True:

        answer = input(
            "\nPose index, or [q] to finish: "
        ).strip().lower()

        if answer == "q":
            break

        try:
            index = int(answer)
            sample = samples[index]

        except (ValueError, KeyError):
            print("Unknown pose index")
            continue

        pose = sample["world_poses"].get(
            "gripper_light"
        )

        if pose is None:
            print("Marker 22 unavailable")
            continue

        std_mm = float(
            np.linalg.norm(pose["std_m"]) * 1000
        )

        count = int(pose["num_measurements"])

        if (
            not np.isfinite(std_mm)
            or std_mm > MAX_POSITION_STD_MM
            or count < MIN_MARKER_MEASUREMENTS
        ):
            print("Marker measurement unreliable")
            continue

        marker_position = np.asarray(
            pose["position_m"]
        )

        marker_rotation = np.asarray(
            pose["rotation"]
        )

        print("\nServo angles:", sample["servo_angles"])

        print(
            "Marker position [cm]:",
            np.round(marker_position * 100, 2)
        )

        print("Marker std [mm]:", round(std_mm, 2))

        confirmed = input(
            "Reference measurements correspond to "
            "this exact pose? [y/N]: "
        ).strip().lower()

        if confirmed != "y":
            continue

        if (
            "point_near_board_m" in sample
            and "point_far_board_m" in sample
        ):

            point_near = np.asarray(
                sample["point_near_board_m"],
                dtype=float
            )

            point_far = np.asarray(
                sample["point_far_board_m"],
                dtype=float
            )

            print("Using captured reference points")

            print("P1 [cm]:", point_near * 100)
            print("P2 [cm]:", point_far * 100)

        else:

            point_near = read_point(
                "P1 near gripper [X Y Z in cm]: "
            )

            point_far = read_point(
                "P2 further along pointing axis "
                "[X Y Z in cm]: "
            )

        try:

            measurement = calculate_local_axis(
                marker_position,
                marker_rotation,
                point_near,
                point_far
            )

        except ValueError as error:

            print("Measurement rejected:", error)
            continue

        measurement.update({
            "pose_index": index,

            "servo_angles": sample["servo_angles"],

            "marker_position_board_m":
                marker_position.tolist(),

            "marker_rotation_board":
                marker_rotation.tolist(),

            "point_near_board_m":
                point_near.tolist(),

            "point_far_board_m":
                point_far.tolist(),

            "marker_std_mm": std_mm
        })

        print(
            "\nLocal pointing axis:",
            np.round(
                measurement["direction_marker"], 4
            )
        )

        measurements.append(measurement)

        try:
            save_results(measurements, source_hash)

        except ValueError as error:
            measurements.pop()
            print("Measurement rejected:", error)

    if measurements:

        save_results(measurements, source_hash)

    else:

        print("No measurements recorded")


if __name__ == "__main__":
    main()
