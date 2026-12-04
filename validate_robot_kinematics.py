"""
Physical validation of the Braccio forward kinematics V2.

- Repeated calibration poses
- Independent test poses
- Manual confirmation before every movement
- Arduino serial communication
- Marker-based position measurements
- JSON, CSV and graphical validation report
"""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import cv2

from robot_kinematics import forward_kinematics
from marker_base_frame import point_in_base_frame

ROOT = Path(__file__).resolve().parent

CALIBRATION_FILE = ROOT / "arm_marker_calibration_mixed.json"
MODEL_FILE = ROOT / "arm_kinematics_v2.json"

SERIAL_PORT = "/dev/cu.usbmodem21201"
BAUD_RATE = 115200

HOME = [90, 90, 90, 90, 90, 73]

REPETITIONS = 3
SETTLE_TIME = 2.0
MAX_STD_MM = 15.0
MIN_MEASUREMENTS = 10

# Diagnostic thresholds, not safety certification.
MEAN_ERROR_LIMIT_MM = 20.0
MAX_ERROR_LIMIT_MM = 50.0

NEW_POSES = [
    [85, 85, 95, 90, 90, 73],
    [95, 95, 85, 90, 90, 73],
    [90, 85, 85, 95, 90, 73],
    [90, 95, 95, 85, 90, 73],
    [85, 90, 90, 95, 95, 73],
]


def load_test_poses():

    calibration = json.loads(
        CALIBRATION_FILE.read_text()
    )

    model = json.loads(MODEL_FILE.read_text())
    if model.get("coordinate_frame") != "base_marker_20":
        raise RuntimeError("V2 model must use base_marker_20 coordinates")

    samples = {
        s["pose_index"]: s
        for s in calibration["samples"]
    }

    existing_angles = {
        tuple(s["servo_angles"])
        for s in samples.values()
    }

    worst = sorted(
        (
            item for item in model["per_pose_errors"]
            if item["pose_index"] != 0
            and item["pose_index"] not in model.get("excluded_pose_indices", [])
        ),
        key=lambda x: x["error_mm"],
        reverse=True
    )[:5]

    tests = [{
        "name": "HOME",
        "type": "reference",
        "angles": HOME.copy(),
        "pose_index": 0
    }]

    for item in worst:

        index = item["pose_index"]

        tests.append({
            "name": f"POSE_{index}",
            "type": "repeat",
            "angles": samples[index]["servo_angles"],
            "pose_index": index,
            "previous_cv_error_mm": item["error_mm"]
        })

    for i, angles in enumerate(NEW_POSES):

        if tuple(angles) in existing_angles:
            raise ValueError(
                f"NEW_{i + 1} is already in calibration data"
            )

        tests.append({
            "name": f"NEW_{i + 1}",
            "type": "independent",
            "angles": angles,
            "pose_index": None
        })

    # Check individual calibrated angle limits.
    for test in tests:
        forward_kinematics(test["angles"])

    return tests


def send_command(arduino, command, expected):

    arduino.reset_input_buffer()

    arduino.write(
        (command + "\n").encode("ascii")
    )

    arduino.flush()

    deadline = time.monotonic() + 20

    while time.monotonic() < deadline:

        response = arduino.readline().decode(
            "utf-8", errors="replace"
        ).strip()

        if not response:
            continue

        print("Arduino:", response)

        if response == expected:
            return

        if (
            response.startswith("ARM_")
            or response.startswith("BASE_")
            or response.startswith("ERROR")
            or response.startswith("UNKNOWN")
        ):
            raise RuntimeError(response)

    raise TimeoutError(
        f"No {expected} for command {command}"
    )


def move_arm(arduino, angles):

    command = "ARM," + ",".join(
        str(int(a)) for a in angles
    )

    send_command(
        arduino,
        command,
        expected="ARM_OK"
    )

    time.sleep(SETTLE_TIME)


def capture_base_reference(cameras):
    from arm_marker_calibration import acquire_marker_positions

    poses = acquire_marker_positions(
        cameras,
        on_frame=lambda camera, image, corners: show_marker_frame(
            camera, image, corners, pump_events=True, target_id=20
        ),
    )
    base = poses.get("base")
    if base is None:
        raise RuntimeError("Base marker 20 not detected")
    std_mm = float(np.linalg.norm(base["std_m"]) * 1000)
    if std_mm > MAX_STD_MM or base["num_measurements"] < MIN_MEASUREMENTS:
        raise RuntimeError(f"Unreliable base marker 20: std {std_mm:.2f} mm")
    print(f"Base marker 20 captured: std {std_mm:.2f} mm")
    return {
        "position": np.asarray(base["position"]).tolist(),
        "rotation": np.asarray(base["rotation"]).tolist(),
        "std_mm": std_mm,
        "num_measurements": int(base["num_measurements"]),
    }


def measure_gripper(cameras, base_reference):

    # Adapter to your existing calibration script.
    from arm_marker_calibration import (
        acquire_marker_positions
    )

    poses = acquire_marker_positions(
        cameras,
        on_frame=lambda camera, image, marker_corners: show_marker_frame(
            camera, image, marker_corners, pump_events=True
        ),
    )

    pose = poses.get("gripper_light")

    if pose is None:
        raise RuntimeError("Marker 22 not detected")

    position = np.asarray(
        pose["position"],
        dtype=float
    )

    std_mm = float(
        np.linalg.norm(pose["std_m"]) * 1000
    )

    count = int(pose["num_measurements"])

    if position.shape != (3,):
        raise RuntimeError("Invalid marker position")

    if not np.all(np.isfinite(position)):
        raise RuntimeError("Non-finite marker position")

    if not np.isfinite(std_mm):
        raise RuntimeError("Invalid measurement variance")

    position_base = point_in_base_frame(position, base_reference)
    rotation_base = (
        np.asarray(base_reference["rotation"]).T
        @ np.asarray(pose["rotation"])
    )

    return {
        "position_m": position_base.tolist(),
        "position_board_m": position.tolist(),
        "rotation": rotation_base.tolist(),
        "std_mm": std_mm,
        "num_measurements": count,
        "valid": (
            std_mm <= MAX_STD_MM
            and count >= MIN_MEASUREMENTS
        )
    }


def evaluate_measurement(test, measurement, repetition):

    predicted = np.asarray(
        forward_kinematics(test["angles"])
    )

    measured = np.asarray(
        measurement["position_m"]
    )

    difference_mm = (
        predicted - measured
    ) * 1000

    error_mm = float(
        np.linalg.norm(difference_mm)
    )

    result = {
        "name": test["name"],
        "type": test["type"],
        "pose_index": test["pose_index"],
        "servo_angles": test["angles"],
        "repetition": repetition,

        "predicted_position_m": predicted.tolist(),
        "measured_position_m": measured.tolist(),
        "measured_position_board_m": measurement["position_board_m"],

        "difference_mm": difference_mm.tolist(),
        "error_mm": error_mm,

        "measurement_std_mm": measurement["std_mm"],
        "num_measurements": measurement["num_measurements"],
        "rotation": measurement["rotation"],
        "valid": measurement["valid"]
    }

    print("\nPredicted in base marker 20 [cm]:", predicted.round(4) * 100)
    print("Measured  in base marker 20 [cm]:", measured.round(4) * 100)
    print(f"Position error: {error_mm:.2f} mm")
    print(f"Marker std: {measurement['std_mm']:.2f} mm")

    if not measurement["valid"]:
        print("WARNING: Unreliable marker measurement")

    return result


def error_metrics(rows):

    valid = [r for r in rows if r["valid"]]

    if not valid:
        return None

    errors = np.asarray([
        r["error_mm"] for r in valid
    ])

    return {
        "count": len(valid),
        "mean_error_mm": float(errors.mean()),
        "median_error_mm": float(np.median(errors)),
        "rmse_mm": float(np.sqrt(np.mean(errors**2))),
        "p90_error_mm": float(np.percentile(errors, 90)),
        "max_error_mm": float(errors.max())
    }


def summarize(results):

    summary = {}

    names = list(dict.fromkeys(
        r["name"] for r in results
    ))

    for name in names:

        rows = [
            r for r in results
            if r["name"] == name
        ]

        valid = [r for r in rows if r["valid"]]

        metrics = error_metrics(rows)

        if metrics is None:
            summary[name] = {
                "valid_repetitions": 0,
                "total_repetitions": len(rows)
            }
            continue

        positions = np.asarray([
            r["measured_position_m"]
            for r in valid
        ])

        center = positions.mean(axis=0)

        distances = np.linalg.norm(
            positions - center,
            axis=1
        ) * 1000

        metrics.update({
            "valid_repetitions": len(valid),
            "total_repetitions": len(rows),
            "repeatability_mm": (
                float(np.sqrt(np.mean(distances**2)))
                if len(valid) >= 2 else None
            )
        })

        if len(valid) >= 2:

            pairwise = np.linalg.norm(
                positions[:, None, :]
                - positions[None, :, :],
                axis=2
            )

            metrics["max_repeat_distance_mm"] = float(
                pairwise.max() * 1000
            )

        summary[name] = metrics

    return summary


def save_results(results, output, base_reference):

    output.mkdir(parents=True, exist_ok=True)
    model_bytes = MODEL_FILE.read_bytes()
    model_data = json.loads(model_bytes)

    independent = [
        r for r in results
        if r["type"] == "independent"
    ]

    independent_metrics = error_metrics(independent)

    report = {
        "model": MODEL_FILE.name,
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "coordinate_frame": "base_marker_20",
        "base_reference_board_frame": base_reference,
        "camera_extrinsics_sha256": hashlib.sha256(
            (ROOT / "camera_extrinsics.json").read_bytes()
        ).hexdigest(),
        "unvalidated_pose_indices": model_data.get(
            "unvalidated_pose_indices", []
        ),
        "total_measurements": len(results),
        "invalid_measurements": sum(
            not r["valid"] for r in results
        ),
        "overall": error_metrics(results),
        "independent": independent_metrics,
        "per_pose": summarize(results),
        "measurements": results,

        # Never enable automatic control here.
        "inverse_kinematics_safe": False
    }

    json_file = output / "validation_report.json"

    json_file.write_text(
        json.dumps(report, indent=2)
    )

    if results:

        csv_file = output / "validation_results.csv"

        fields = [
            "name",
            "type",
            "pose_index",
            "repetition",
            "servo_angles",
            "predicted_position_m",
            "measured_position_m",
            "measured_position_board_m",
            "error_mm",
            "measurement_std_mm",
            "num_measurements",
            "valid"
        ]

        with csv_file.open("w", newline="") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fields,
                extrasaction="ignore"
            )

            writer.writeheader()
            writer.writerows(results)

    return report


def plot_results(results, output):

    valid = [r for r in results if r["valid"]]

    if not valid:
        print("No valid measurements to plot")
        return

    labels = [
        f"{r['name']}-{r['repetition']}"
        for r in valid
    ]

    errors = [r["error_mm"] for r in valid]

    colors = [
        "tab:blue"
        if r["type"] != "independent"
        else "tab:orange"
        for r in valid
    ]

    fig, ax = plt.subplots(figsize=(15, 5))

    ax.bar(
        np.arange(len(errors)),
        errors,
        color=colors
    )

    ax.axhline(
        MEAN_ERROR_LIMIT_MM,
        linestyle="--",
        color="green",
        label="20 mm reference"
    )

    ax.axhline(
        MAX_ERROR_LIMIT_MM,
        linestyle="--",
        color="red",
        label="50 mm reference"
    )

    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(
        labels,
        rotation=90
    )

    ax.set_ylabel("Position error [mm]")
    ax.set_title("Physical forward kinematics validation")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output / "position_errors.png",
        dpi=200
    )

    plt.close(fig)

    # 3D comparison
    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(111, projection="3d")

    predicted = np.asarray([
        r["predicted_position_m"]
        for r in valid
    ])

    measured = np.asarray([
        r["measured_position_m"]
        for r in valid
    ])

    ax.scatter(
        *predicted.T,
        label="Predicted",
        color="tab:blue"
    )

    ax.scatter(
        *measured.T,
        label="Measured",
        color="tab:orange"
    )

    for p, m in zip(predicted, measured):

        points = np.vstack([p, m])

        ax.plot(
            *points.T,
            color="gray",
            alpha=0.5
        )

    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_zlabel("Z [m]")
    ax.set_title("Predicted vs. measured gripper position")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output / "position_comparison_3d.png",
        dpi=200
    )

    plt.close(fig)


def confirm_motion(test, repetition, previous):

    print("\n" + "=" * 50)
    print("Test:", test["name"])
    print("Type:", test["type"])
    print("Repetition:", repetition)
    print("Previous angles:", previous)
    print("Target angles:", test["angles"])

    answer = input(
        "[m] Confirm movement, "
        "[s] Skip, [q] Quit: "
    ).strip().lower()

    return answer


def show_marker_frame(
    camera, image, marker_corners, pump_events=False, target_id=22
):
    marker_ids = sorted(marker_corners)
    target_found = target_id in marker_corners
    status = (
        f"Marker {target_id}: TRACKING"
        if target_found
        else f"Marker {target_id}: NOT DETECTED"
    )
    color = (0, 220, 0) if target_found else (0, 0, 255)

    cv2.putText(
        image,
        f"{camera['name']} | {status}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        color,
        2,
    )
    cv2.putText(
        image,
        "Detected IDs: " + (", ".join(map(str, marker_ids)) or "none"),
        (20, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )

    cv2.imshow(f"{camera['name']} - Marker Tracking", image)
    if pump_events:
        cv2.waitKey(1)


def preview_camera_until_action(cameras):
    from arm_marker_calibration import frame_to_bgr, detect_markers

    print("\nLive camera preview: Marker 22 must show TRACKING.")
    print("[c] Capture, [s] Skip, [q] Quit")

    while True:
        for camera in cameras:
            frames = camera["pipeline"].wait_for_frames(100)
            if frames is None:
                continue

            color_frame = frames.get_color_frame()
            if not color_frame:
                continue

            image = frame_to_bgr(color_frame)
            if image is None:
                continue

            marker_corners = detect_markers(image)

            if marker_corners:
                corners = [
                    corners.astype(np.float32).reshape(1, 4, 2)
                    for corners in marker_corners.values()
                ]
                ids = np.asarray([
                    [marker_id]
                    for marker_id in marker_corners
                ], dtype=np.int32)
                cv2.aruco.drawDetectedMarkers(image, corners, ids)
            show_marker_frame(camera, image, marker_corners)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("c"):
            return "c"
        if key == ord("s"):
            return "s"
        if key in (ord("q"), 27):
            return "q"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Enable manually confirmed hardware tests"
    )

    parser.add_argument(
        "--port",
        default=SERIAL_PORT
    )

    args = parser.parse_args()

    tests = load_test_poses()

    print("\n--- Planned validation poses ---")

    for test in tests:

        predicted = forward_kinematics(
            test["angles"]
        )

        print(
            test["name"],
            test["angles"],
            "Prediction in base marker 20 [cm]:",
            np.round(predicted * 100, 2)
        )

    if not args.execute:
        print("\nDRY RUN: No hardware connected.")
        return

    import serial
    from arm_marker_calibration import initialize_cameras, load_camera_poses

    output = ROOT / "validation_results" / time.strftime(
        "%Y%m%d_%H%M%S"
    )

    results = []
    cameras = None
    arduino = None
    previous = None
    base_reference = None

    print("\nWARNING: Supervised hardware test.")
    print("Clear the complete robot workspace.")
    print("Verify camera and marker mounting.")
    print("Keep physical power disconnect accessible.")
    print("Check every trajectory before confirmation.")

    if input("Type START to connect: ") != "START":
        return

    try:

        _, cameras = initialize_cameras()

        if not load_camera_poses(cameras):
            raise RuntimeError(
                "camera_extrinsics.json fehlt oder ist unvollständig"
            )

        print("Capturing fixed base marker 20 for this camera setup...")
        base_reference = capture_base_reference(cameras)

        arduino = serial.Serial(
            args.port,
            BAUD_RATE,
            timeout=0.5
        )

        time.sleep(3)

        send_command(
            arduino,
            "PING",
            expected="PONG"
        )

        # Enable arm movement before the first ARM command.
        send_command(
            arduino,
            "HOME",
            expected="ARM HOME"
        )

        # Change approach order between repetitions.
        for repetition in range(1, REPETITIONS + 1):

            if repetition == 1:
                order = tests
            elif repetition == 2:
                order = list(reversed(tests))
            else:
                order = tests[::2] + tests[1::2]

            for test in order:

                answer = confirm_motion(
                    test,
                    repetition,
                    previous
                )

                if answer == "q":
                    return

                if answer != "m":
                    continue

                move_arm(
                    arduino,
                    test["angles"]
                )

                previous = test["angles"]

                answer = preview_camera_until_action(cameras)

                if answer == "q":
                    return

                if answer != "c":
                    continue

                try:

                    measurement = measure_gripper(
                        cameras, base_reference
                    )

                    result = evaluate_measurement(
                        test,
                        measurement,
                        repetition
                    )

                    results.append(result)

                    # Save after every completed measurement.
                    save_results(results, output, base_reference)

                except RuntimeError as error:
                    print("Measurement failed:", error)

        # Optional, manually confirmed return.
        if input("Return to HOME? [m/N]: ") == "m":
            move_arm(arduino, HOME)

    except KeyboardInterrupt:
        print("\nValidation interrupted")

    finally:

        if arduino is not None:

            try:
                send_command(
                    arduino,
                    "STOP",
                    expected="ARM_STOPPED"
                )
            except Exception as error:
                print("STOP not confirmed:", error)
                print("Use physical power disconnect.")

            arduino.close()

        if cameras is not None:

            for camera in cameras:
                try:
                    camera["pipeline"].stop()
                except Exception as error:
                    print("Camera cleanup:", error)

            cv2.destroyAllWindows()

        if results:

            report = save_results(
                results,
                output,
                base_reference
            )

            plot_results(results, output)

            print("\n--- Overall results ---")
            print(json.dumps(report["overall"], indent=2))

            print("\n--- Independent validation ---")
            print(json.dumps(report["independent"], indent=2))

            print("\nResults saved in:", output)

        print("Validation finished.")


if __name__ == "__main__":
    main()
