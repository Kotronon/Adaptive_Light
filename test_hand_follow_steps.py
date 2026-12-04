"""Supervised Braccio test with manual poses or hand-driven calibrated poses."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from robot_kinematics import forward_kinematics, data as model_data
from marker_base_frame import point_in_base_frame
from workspace import (
    load_workspace,
    project_hand_to_workspace,
    workspace_geometry,
)
from test_static_hand_follow import capture_stationary_hand, measure_gripper_after_move

ROOT = Path(__file__).resolve().parent
SPOT_CALIBRATION_FILE = ROOT / "spot_servo_calibration.json"
# Keep this pose synchronized with HOME_* in SpotlightController/src/main.cpp.
HOME = [90, 90, 50, 20, 90, 73]
AUTO_JOINT_INDICES = (0, 1, 2, 3, 4)
BASE_MIN_ANGLE = 40
BASE_MAX_ANGLE = 130
BASE_CENTER_ANGLE = (BASE_MIN_ANGLE + BASE_MAX_ANGLE) // 2
BASE_SWING_DEG = (BASE_MAX_ANGLE - BASE_MIN_ANGLE) // 2
BASE_FOLLOW_DIRECTION = 1
SPOT_SERVO_LIMITS = {1: (40, 120), 2: (10, 170)}


def base_target_for_hand(hand, workspace, swing_deg=BASE_SWING_DEG,
                         direction=BASE_FOLLOW_DIRECTION):
    """Map hand position across the table's left-right axis to base yaw."""
    origin, _, _, axis_v, corners_2d = workspace_geometry(
        workspace["corners_base_m"]
    )
    projected, inside = project_hand_to_workspace(hand, workspace)
    if not inside:
        return None

    # In this workspace definition axis_u follows the short/depth direction;
    # the user's left-right hand motion follows axis_v.
    lateral = float(np.dot(projected - origin, axis_v))
    lower = float(np.min(corners_2d[:, 1]))
    upper = float(np.max(corners_2d[:, 1]))
    center = (lower + upper) / 2.0
    half_width = (upper - lower) / 2.0
    if half_width <= 1e-6:
        return None

    normalized = np.clip((lateral - center) / half_width, -1.0, 1.0)
    return int(round(BASE_CENTER_ANGLE + direction * swing_deg * normalized))


def load_spot_calibrations(workspace):
    """Load whichever spot models are present and validate their metadata."""
    if not SPOT_CALIBRATION_FILE.is_file():
        raise FileNotFoundError(
            f"Spot calibration not found: {SPOT_CALIBRATION_FILE}"
        )

    data = json.loads(SPOT_CALIBRATION_FILE.read_text(encoding="utf-8"))
    if data.get("coordinate_frame") != "base_marker_20_workspace_normalized":
        raise ValueError("Spot calibration uses an unsupported coordinate frame")
    if data.get("workspace_file") != "workspace_base.json":
        raise ValueError("Spot calibration was made for a different workspace file")

    current_hash = hashlib.sha256(
        (ROOT / "camera_extrinsics.json").read_bytes()
    ).hexdigest()
    if data.get("camera_extrinsics_sha256") != current_hash:
        raise RuntimeError(
            "Spot calibration and camera extrinsics differ; recalibrate the spots"
        )

    spot_models = {}
    centers = {}
    all_models = data.get("models", {})
    all_centers = data.get("aimed_center_angles", {})
    limits_by_spot = data.get("angle_limits_by_spot", {})
    legacy_limits = data.get("angle_limits_deg", {})
    for spot_id in (1, 2):
        model = all_models.get(str(spot_id))
        if model is None:
            continue
        physical_min, physical_max = SPOT_SERVO_LIMITS[spot_id]
        limits = model.get("angle_limits_deg")
        if not isinstance(limits, dict):
            limits = limits_by_spot.get(str(spot_id), legacy_limits)
        angle_min = int(limits.get("min", physical_min))
        angle_max = int(limits.get("max", physical_max))
        if (angle_min < physical_min or angle_max > physical_max
                or angle_min >= angle_max):
            raise ValueError(
                f"Spot {spot_id} calibration limits must stay within "
                f"{physical_min}–{physical_max} degrees"
            )
        pan_coefficients = np.asarray(model.get("pan_coefficients_deg"), dtype=float)
        tilt_coefficients = np.asarray(model.get("tilt_coefficients_deg"), dtype=float)
        if (pan_coefficients.shape != (3,) or tilt_coefficients.shape != (3,)
                or not np.all(np.isfinite(pan_coefficients))
                or not np.all(np.isfinite(tilt_coefficients))):
            raise ValueError(f"Spot {spot_id} calibration coefficients are invalid")

        center = all_centers.get(str(spot_id))
        if (not isinstance(center, list) or len(center) != 2
                or any(not angle_min <= int(angle) <= angle_max for angle in center)):
            raise ValueError(
                f"Spot {spot_id} center angles are missing or outside servo limits"
            )

        model = dict(model)
        model["pan_coefficients_deg"] = pan_coefficients
        model["tilt_coefficients_deg"] = tilt_coefficients
        model["angle_min"] = angle_min
        model["angle_max"] = angle_max
        spot_models[spot_id] = model
        centers[spot_id] = [int(center[0]), int(center[1])]

    if not spot_models:
        raise ValueError("Spot calibration does not contain spot 1 or spot 2")
    return data, spot_models, centers


def spot_target_for_hand(hand, workspace, model):
    """Map the hand's table projection to one spot's pan/tilt angles."""
    projected, inside = project_hand_to_workspace(hand, workspace)
    if not inside:
        return None, None

    origin, _, axis_u, axis_v, corners_2d = workspace_geometry(
        workspace["corners_base_m"]
    )
    local = np.asarray([
        np.dot(projected - origin, axis_u),
        np.dot(projected - origin, axis_v),
    ])
    lower = np.min(corners_2d, axis=0)
    upper = np.max(corners_2d, axis=0)
    span = upper - lower
    if np.any(span < 1e-6):
        return None, None

    normalized = 2.0 * (local - lower) / span - 1.0
    normalized = np.clip(normalized, -1.0, 1.0)
    features = np.asarray([1.0, normalized[0], normalized[1]])
    pan = float(features @ model["pan_coefficients_deg"])
    tilt = float(features @ model["tilt_coefficients_deg"])
    angle_min, angle_max = model["angle_min"], model["angle_max"]
    target = [
        int(round(np.clip(pan, angle_min, angle_max))),
        int(round(np.clip(tilt, angle_min, angle_max))),
    ]
    return target, normalized


def smooth_position(current, previous, elapsed_s, time_constant_s):
    position = np.asarray(current, dtype=float)
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        raise ValueError("Position must be a finite XYZ vector")
    if time_constant_s <= 0 or elapsed_s < 0:
        raise ValueError("Filter time values must be positive")
    if previous is None:
        return position.copy()

    previous_position = np.asarray(previous, dtype=float)
    if previous_position.shape != (3,) or not np.all(np.isfinite(previous_position)):
        raise ValueError("Previous position must be a finite XYZ vector")
    alpha = -math.expm1(-elapsed_s / time_constant_s)
    return previous_position + alpha * (position - previous_position)


def rate_limit_angles(target_angles, current_angles, elapsed_s,
                      max_rate_deg_s, max_step_deg=3, deadband_deg=2):
    target = np.asarray(target_angles, dtype=float)
    current = np.asarray(current_angles, dtype=float)
    if target.shape != (6,) or current.shape != (6,):
        raise ValueError("Servo positions must contain six angles")
    if not np.all(np.isfinite(target)) or not np.all(np.isfinite(current)):
        raise ValueError("Servo angles must be finite")
    if elapsed_s < 0 or max_rate_deg_s <= 0 or max_step_deg <= 0:
        raise ValueError("Rate-limit values must be positive")

    step_limit = min(max_step_deg, max(1, int(max_rate_deg_s * elapsed_s)))
    result = np.rint(current).astype(int)
    for index in AUTO_JOINT_INDICES:
        difference = target[index] - current[index]
        if abs(difference) >= deadband_deg:
            result[index] += int(np.sign(difference) * min(abs(difference), step_limit))
    return result.tolist()


def wait_for_arduino_ping(arduino, timeout_s=30.0):
    """Wait through Braccio startup and retry the harmless PING command."""
    deadline = time.monotonic() + timeout_s
    next_ping_time = time.monotonic()
    last_lines = []

    while time.monotonic() < deadline:
        now = time.monotonic()
        if now >= next_ping_time:
            arduino.write(b"PING\n")
            arduino.flush()
            next_ping_time = now + 1.0

        while arduino.in_waiting:
            line = arduino.readline().decode(
                "utf-8", errors="replace"
            ).strip()
            if not line:
                continue

            print("Arduino startup:" if line == "READY" else "Arduino:", line)
            last_lines.append(line)
            last_lines = last_lines[-5:]
            if line == "PONG":
                return
            if line == "READY":
                # The first PING may arrive while Braccio.begin() is still
                # running. Retry as soon as setup has completed.
                next_ping_time = time.monotonic()

        time.sleep(0.01)

    detail = f"; last Arduino lines: {last_lines}" if last_lines else ""
    raise TimeoutError(f"No PONG after waiting for Arduino startup{detail}")


def load_candidates(workspace):
    source = ROOT / model_data["input"]
    source_bytes = source.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != model_data.get("input_sha256"):
        raise RuntimeError("V2 calibration data changed since model fitting")
    excluded = set(model_data.get("excluded_pose_indices", []))
    candidates = []
    for sample in json.loads(source_bytes)["samples"]:
        if sample["pose_index"] in excluded:
            continue
        gripper = sample["world_poses"].get("gripper_light")
        if gripper is None or np.linalg.norm(gripper["std_m"]) * 1000 > 30:
            continue
        angles = sample["servo_angles"]
        predicted = forward_kinematics(angles)
        if project_hand_to_workspace(predicted, workspace)[1]:
            continue  # Keep the gripper marker outside the hand tracking area.
        candidates.append((sample["pose_index"], angles, predicted))
    if not candidates:
        raise RuntimeError("No calibrated gripper poses outside the hand area")
    return candidates


def choose_pose(hand, current_angles, candidates, min_distance_mm,
                max_distance_mm, max_joint_change_deg):
    choices = []
    for index, angles, predicted in candidates:
        distance_mm = float(np.linalg.norm(predicted - hand) * 1000)
        if not min_distance_mm <= distance_mm <= max_distance_mm:
            continue
        joint_change = max(abs(a - b) for a, b in zip(angles[:5], current_angles[:5]))
        if joint_change > max_joint_change_deg:
            continue
        choices.append((distance_mm, joint_change, index, angles, predicted))
    if not choices:
        return None
    distance_mm, joint_change, index, angles, predicted = min(
        choices, key=lambda item: (item[0], item[1])
    )
    return {"pose_index": index, "servo_angles": angles,
            "predicted_gripper_base_m": predicted.tolist(),
            "predicted_hand_distance_mm": distance_mm,
            "max_joint_change_deg": joint_change}


def confirm_in_camera(cameras, base_reference, captured_hand, workspace, plan):
    import cv2
    import hand_tracking as tracking

    print("Camera window: m = move, s = skip, q = quit")
    while True:
        for camera in cameras:
            tracking.process_camera(camera)
        valid = [camera for camera in cameras if camera["display_valid"]]
        board = tracking.fuse_world_positions(valid)
        hand = point_in_base_frame(board, base_reference) if board is not None else None
        stable = (hand is not None
                  and project_hand_to_workspace(hand, workspace)[1]
                  and np.linalg.norm(hand - captured_hand) * 1000 <= 30)
        image = next((c["last_image"] for c in cameras if c["last_image"] is not None), None)
        if image is not None:
            view = image.copy()
            cv2.putText(view, f"Pose {plan['pose_index']} | m move, s skip, q quit",
                        (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            cv2.putText(view, "HAND STABLE" if stable else "HOLD HAND AT CAPTURED POSITION",
                        (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 255, 0) if stable else (0, 0, 255), 2)
            cv2.imshow("Static hand target", view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return "q"
        if key == ord("s"):
            return "s"
        if key == ord("m") and stable:
            return "m"


def run_auto_follow(cameras, workspace, arduino, args, results):
    import cv2
    import hand_tracking as tracking

    if not tracking.load_camera_calibration(cameras):
        raise RuntimeError("Camera calibration missing")
    saved_hash = workspace.get("camera_extrinsics_sha256")
    current_hash = hashlib.sha256((ROOT / "camera_extrinsics.json").read_bytes()).hexdigest()
    if saved_hash != current_hash:
        raise RuntimeError("Camera calibration changed; capture marker 20 again with calibrate_workspace.py")
    base_reference = workspace["base_reference_board_frame"]
    point_in_base_frame([0, 0, 0], base_reference)
    tracking.initialize_hsv_controls()

    spot_data = None
    spot_models = {}
    current_spot_angles = {}
    if not args.no_spot_follow:
        spot_data, spot_models, current_spot_angles = load_spot_calibrations(workspace)
        print("Spot hand-follow enabled for:", sorted(spot_models))
        missing_spots = sorted({1, 2} - set(spot_models))
        if missing_spots:
            print(
                "No calibration for spot(s):", missing_spots,
                "; those spots will not receive follow commands."
            )
        print("Spot center pan/tilt:", current_spot_angles)
        print(
            "NOTE: the spot calibration was captured at one robot pose; "
            "base rotation is not compensated."
        )
        for spot_id, model in spot_models.items():
            fit_rmse = np.asarray(model.get("fit_rmse_deg", [np.nan, np.nan]))
            print(
                f"Spot {spot_id} fit RMSE [deg]:",
                np.round(fit_rmse, 2).tolist(),
            )
            samples = spot_data.get("samples", {}).get(str(spot_id), [])
            if samples:
                sample_uv = np.asarray(
                    [sample["workspace_uv_normalized"] for sample in samples],
                    dtype=float,
                )
                u_min, v_min = np.min(sample_uv, axis=0)
                u_max, v_max = np.max(sample_uv, axis=0)
                if u_min > -0.5 or u_max < 0.5 or v_min > -0.5 or v_max < 0.5:
                    print(
                        f"CALIBRATION WARNING Spot {spot_id}: samples cover "
                        f"only part of the workspace (u={u_min:.2f}..{u_max:.2f}, "
                        f"v={v_min:.2f}..{v_max:.2f}); targets outside that "
                        "area are extrapolated."
                    )
        if spot_data.get("source_note"):
            print("Calibration note:", spot_data["source_note"])
        if arduino is not None:
            from validate_robot_kinematics import send_command
            for spot_id, angles in current_spot_angles.items():
                command = f"SPOT,{spot_id},{angles[0]},{angles[1]}"
                print(f"Setting Spot {spot_id} center:", command)
                send_command(arduino, command, "SPOT_OK")
    else:
        print("Spot follow disabled; the arm base alone follows the hand.")

    active = arduino is not None
    smoothed_hand = None
    last_valid_time = time.monotonic()
    tracking_since = None
    last_command_time = time.monotonic()
    previous_update_time = last_command_time
    current_angles = [BASE_CENTER_ANGLE, *args.fixed_arm_angles]
    target_motion_active = False
    print("Automatic follow: base rotates; shoulder, elbow, and wrist stay fixed.")
    print("Base sweep:", BASE_CENTER_ANGLE - args.base_swing_deg,
          "to", BASE_CENTER_ANGLE + args.base_swing_deg, "degrees")
    print("Automatic following starts after START when the hand is stable inside the area")
    print("Camera window: a = pause/resume, q = quit")

    while True:
        for camera in cameras:
            tracking.process_camera(camera)
        now = time.monotonic()
        fresh = [
            camera for camera in cameras
            if camera["display_valid"] and camera["world_position"] is not None
        ]
        valid = fresh
        if not valid:
            # Brief detector/frame dropouts should not stop the base between
            # adjacent camera updates. Use only the most recent cached point.
            recent = [
                camera for camera in cameras
                if camera["world_position"] is not None
                and camera["last_valid_position_time"] is not None
                and now - camera["last_valid_position_time"] <= 0.25
            ]
            if recent:
                valid = [max(recent, key=lambda camera: camera["last_valid_position_time"])]
        fresh_available = bool(fresh)
        board = tracking.fuse_world_positions(valid, previous_position=smoothed_hand)
        hand = point_in_base_frame(board, base_reference) if board is not None else None
        inside = hand is not None and project_hand_to_workspace(hand, workspace)[1]
        elapsed_s = max(0.0, now - previous_update_time)
        previous_update_time = now
        if inside:
            if tracking_since is None:
                tracking_since = now
            if fresh_available:
                last_valid_time = now
            smoothed_hand = smooth_position(
                hand, smoothed_hand, elapsed_s, args.filter_time_constant
            )
        else:
            tracking_since = None
            if now - last_valid_time > 0.5:
                smoothed_hand = None

        target_angles = None
        target_spot_angles = {}
        target_spot_uv = None
        target_invalid_reason = "HAND NOT TRACKED INSIDE AREA"

        if inside and smoothed_hand is not None:
            base_target = base_target_for_hand(
                smoothed_hand,
                workspace,
                swing_deg=args.base_swing_deg,
                direction=args.base_direction,
            )
            if base_target is None:
                target_invalid_reason = "HAND OUTSIDE TRACKING WIDTH"
            else:
                target_angles = [base_target, *args.fixed_arm_angles]
                for spot_id, model in spot_models.items():
                    target, normalized_uv = spot_target_for_hand(
                        smoothed_hand, workspace, model
                    )
                    if target is not None:
                        target_spot_angles[spot_id] = target
                        if target_spot_uv is None:
                            target_spot_uv = normalized_uv

        image = next((c["last_image"] for c in cameras if c["last_image"] is not None), None)
        if image is not None:
            view = image.copy()
            mode = (
                ("ACTIVE" if inside else "WAITING FOR HAND") if active else "PAUSED"
            ) if arduino else "PREVIEW"
            spot_label = "+".join(f"SPOT{spot_id}" for spot_id in sorted(spot_models))
            follow_label = f"BASE + {spot_label}" if spot_models else "BASE"
            cv2.putText(view, f"HAND-DRIVEN {follow_label} FOLLOW {mode} | a toggle, q quit", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0) if active else (0, 0, 255), 2)
            status = "HAND INSIDE" if inside else "HAND OUTSIDE / NOT TRACKED"
            cv2.putText(view, status, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 255, 0) if inside else (0, 0, 255), 2)
            if target_angles is not None:
                target_label = f"Base target: {target_angles[0]} deg"
            else:
                target_label = target_invalid_reason
            cv2.putText(view, target_label, (20, 105), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (255, 255, 255) if target_angles is not None else (0, 0, 255), 2)
            if spot_models:
                if target_spot_angles:
                    spot_targets_text = " | ".join(
                        f"S{spot_id} P{angles[0]} T{angles[1]}"
                        for spot_id, angles in sorted(target_spot_angles.items())
                    )
                    spot_label = f"Spot targets: {spot_targets_text}"
                else:
                    spot_label = "Spots: holding last targets"
                if target_spot_uv is not None:
                    spot_label += (
                        f" | table u,v {target_spot_uv[0]:.2f},"
                        f"{target_spot_uv[1]:.2f}"
                    )
                cv2.putText(view, spot_label, (20, 140), cv2.FONT_HERSHEY_SIMPLEX,
                            0.60, (255, 255, 255), 2)
            current_label = f"Current base: {current_angles[0]} deg"
            if current_spot_angles:
                spot_current_text = " | ".join(
                    f"S{spot_id} P{angles[0]} T{angles[1]}"
                    for spot_id, angles in sorted(current_spot_angles.items())
                )
                current_label += f" | {spot_current_text}"
            cv2.putText(view, current_label, (20, 175), cv2.FONT_HERSHEY_SIMPLEX,
                        0.60, (255, 255, 255), 2)


            cv2.imshow("Static hand target", view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return
        if key == ord("a") and arduino is not None:
            active = not active
            if not active:
                from validate_robot_kinematics import send_command
                send_command(arduino, "HOLD", "ARM_HELD")
                last_command_time = time.monotonic()
                target_motion_active = False
            print("Automatic following", "active" if active else "paused")

        if active and arduino is not None and target_angles is None and target_motion_active:
            from validate_robot_kinematics import send_command
            send_command(arduino, "HOLD", "ARM_HELD")
            last_command_time = time.monotonic()
            target_motion_active = False
            continue

        if target_angles is None or tracking_since is None:
            continue

        if now - tracking_since < 0.10:
            continue

        if arduino is not None and not active:
            continue
        command_elapsed_s = now - last_command_time
        if command_elapsed_s < args.command_interval:
            continue
        next_angles = target_angles.copy()
        base_changed = next_angles != current_angles
        changed_spots = [
            spot_id
            for spot_id, target in target_spot_angles.items()
            if spot_id in current_spot_angles
            and any(
                abs(angle - current) >= args.spot_deadband_deg
                for angle, current in zip(target, current_spot_angles[spot_id])
            )
        ]
        if not base_changed and not changed_spots:
            continue

        if arduino is None:
            if base_changed:
                current_angles = next_angles.copy()
            for spot_id in changed_spots:
                current_spot_angles[spot_id] = target_spot_angles[spot_id].copy()
            last_command_time = time.monotonic()
            print("SIMULATED targets:", {
                "base": current_angles[0],
                "spots": current_spot_angles,
            })
            continue

        from validate_robot_kinematics import send_command
        if base_changed:
            command = f"BASE,{next_angles[0]}"
            print("Sending target:", command)
            send_command(arduino, command, "BASE_OK")
            current_angles = next_angles
            target_motion_active = True
        for spot_id in changed_spots:
            angles = target_spot_angles[spot_id]
            command = f"SPOT,{spot_id},{angles[0]},{angles[1]}"
            print("Sending target:", command)
            send_command(arduino, command, "SPOT_OK")
            current_spot_angles[spot_id] = angles.copy()

        last_command_time = time.monotonic()
        results.append({
            "timestamp": time.time(),
            "hand_base_m": smoothed_hand.tolist(),
            "base_target_angles": target_angles,
            "base_commanded_angles": current_angles.copy(),
            "spot_target_angles": {
                str(spot_id): angles for spot_id, angles in target_spot_angles.items()
            },
            "spot_commanded_angles": {
                str(spot_id): angles.copy()
                for spot_id, angles in current_spot_angles.items()
            },
            "spot_table_uv_normalized": (
                target_spot_uv.tolist() if target_spot_uv is not None else None
            ),
            "command_interval_s": command_elapsed_s,
            "mode": "base_and_spots_hand_follow" if spot_models
            else "base_only_hand_follow",
        })
        print("Accepted targets:", {
            "base": current_angles[0],
            "spots": current_spot_angles,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Enable robot movement after START")
    parser.add_argument("--auto", action="store_true",
                        help="Follow the hand with the base and calibrated spots 1/2; keep arm joints fixed")
    parser.add_argument("--no-spot-follow", action="store_true",
                        help="Disable spot tracking and rotate only the robot base")
    parser.add_argument("--spot-deadband-deg", type=float, default=1.0,
                        help="Minimum spot pan/tilt change sent to Arduino")
    parser.add_argument("--fixed-arm-angles", nargs=5, type=int,
                        default=[90, 50, 20, 90, 73],
                        metavar=("SHOULDER", "ELBOW", "WRIST_VER", "WRIST_ROT", "GRIPPER"),
                        help="Fixed arm pose used during automatic hand follow")
    parser.add_argument("--base-swing-deg", type=int, default=BASE_SWING_DEG,
                        help="Maximum base rotation from center (default: 45 degrees)")
    parser.add_argument("--base-direction", type=int, choices=(-1, 1), default=BASE_FOLLOW_DIRECTION,
                        help="Set to -1 if the base turns opposite to the hand")
    parser.add_argument("--shoulder-range", nargs=2, type=int, default=[75, 105], metavar=("MIN", "MAX"))
    parser.add_argument("--elbow-range", nargs=2, type=int, default=[75, 105], metavar=("MIN", "MAX"))
    parser.add_argument("--port", default="/dev/cu.usbmodem21201")
    parser.add_argument("--min-hand-distance-mm", type=float, default=150)
    parser.add_argument("--max-hand-distance-mm", type=float, default=500)
    parser.add_argument("--max-joint-change-deg", type=float, default=15)
    parser.add_argument("--filter-time-constant", type=float, default=0.04,
                        help="Hand-position filter time constant in seconds")
    parser.add_argument("--command-interval", type=float, default=0.05,
                        help="Minimum time between incremental servo targets")
    args = parser.parse_args()
    fixed_limits = [(15, 165), (15, 165), (15, 165), (15, 165), (10, 73)]
    if args.auto:
        for angle, (minimum, maximum) in zip(args.fixed_arm_angles, fixed_limits):
            if not minimum <= angle <= maximum:
                parser.error(
                    f"Fixed arm angles must stay within {minimum}-{maximum} degrees"
                )
    if not 1 <= args.base_swing_deg <= BASE_SWING_DEG:
        parser.error(f"--base-swing-deg must be between 1 and {BASE_SWING_DEG}")
    if args.max_joint_change_deg <= 0:
        parser.error("--max-joint-change-deg must be positive")
    if args.filter_time_constant <= 0 or args.command_interval <= 0:
        parser.error("Filter time and command interval must be positive")
    if args.spot_deadband_deg <= 0:
        parser.error("Spot deadband must be positive")
    for label, angle_range in (("Shoulder", args.shoulder_range), ("Elbow", args.elbow_range)):
        if not (65 <= angle_range[0] < angle_range[1] <= 115):
            parser.error(f"{label} range must increase within the calibrated 65-115 degrees")

    follow_mode = (
        "BASE + SPOTS HARDWARE FOLLOW"
        if args.auto and args.execute and not args.no_spot_follow
        else "BASE-ONLY HARDWARE FOLLOW"
        if args.auto and args.execute
        else "HARDWARE STEP TEST"
        if args.execute
        else "PREVIEW ONLY"
    )
    print("\nMODE:", follow_mode if args.execute or not args.auto else "PREVIEW ONLY")
    if args.execute:
        print("Automatic mode follows the hand; step mode requires m for each movement." if args.auto
              else "Each arm movement requires a separate m confirmation.")
        if args.auto:
            print("Shoulder, elbow, and wrist remain at the fixed angles.")
            if not args.no_spot_follow:
                print("Calibrated spot pan/tilt servos follow the hand.")
    else:
        print("No Arduino commands will be sent.")

    workspace = load_workspace()
    candidates = []

    if args.auto:
        print("Automatic mode maps hand position to base angle")
        if not args.no_spot_follow:
            print("Available calibrated spots follow the projected hand position")

    else:
        if model_data.get("coordinate_frame") != "base_marker_20":
            raise RuntimeError("V2 model must use base marker 20 coordinates")
        source = ROOT / model_data["input"]
        current_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        if current_hash != model_data.get("input_sha256"):
            raise RuntimeError(
                "V2 calibration data changed since model fitting"
            )
        candidates = load_candidates(workspace)

        print(
            f"{len(candidates)} measured gripper poses "
            "outside the hand tracking area"
        )

    import hand_tracking as tracking
    _, cameras = tracking.initialize_cameras()
    arduino = None
    results = []
    current_angles = HOME.copy()
    try:
        if args.execute:
            import serial
            from validate_robot_kinematics import send_command

            if input("Type START to enable supervised movement: ").strip() != "START":
                return
            # Keep DTR/RTS low to avoid resetting the Uno while opening serial;
            # a reset interrupts servo pulses and can let the arm sag.
            arduino = serial.Serial()
            arduino.port = args.port
            arduino.baudrate = 115200
            arduino.timeout = 0.5
            arduino.dtr = False
            arduino.rts = False
            arduino.open()
            wait_for_arduino_ping(arduino)
            if args.auto:
                send_command(arduino, f"BASE,{BASE_CENTER_ANGLE}", "BASE_OK")
            else:
                send_command(arduino, "HOME", "ARM HOME")

        if args.auto:
            run_auto_follow(cameras, workspace, arduino, args, results)
            return

        first_capture = True
        while True:
            print("Hold hand still inside yellow area and press SPACE in the camera window; q quits")
            hand, base_reference, hand_std_mm = capture_stationary_hand(
                cameras, initialize_controls=first_capture
            )
            first_capture = False
            plan = choose_pose(hand, current_angles, candidates,
                               args.min_hand_distance_mm, args.max_hand_distance_mm,
                               args.max_joint_change_deg)
            if plan is None:
                closest = min(
                    candidates,
                    key=lambda item: np.linalg.norm(item[2] - hand),
                )
                closest_mm = float(np.linalg.norm(closest[2] - hand) * 1000)
                print(
                    "No eligible pose: nearest measured gripper pose",
                    closest[0], f"is {closest_mm:.1f} mm from the hand."
                )
                print(
                    f"Required distance: {args.min_hand_distance_mm:.0f}-"
                    f"{args.max_hand_distance_mm:.0f} mm; maximum joint change: "
                    f"{args.max_joint_change_deg:.0f} degrees."
                )
                continue
            predicted = np.asarray(plan["predicted_gripper_base_m"])
            print("Hand [cm]:", np.round(hand * 100, 1))
            print("Planned gripper [cm]:", np.round(predicted * 100, 1))
            print("Pose", plan["pose_index"], "angles", plan["servo_angles"],
                  "hand distance [mm]", round(plan["predicted_hand_distance_mm"], 1))
            if plan["servo_angles"] == current_angles:
                print("Robot is already at this selected pose; move the hand to another position")
                continue

            if not args.execute:
                current_angles = plan["servo_angles"]
                continue

            answer = confirm_in_camera(cameras, base_reference, hand, workspace, plan)
            if answer == "q":
                break
            if answer != "m":
                continue

            command = "ARM," + ",".join(map(str, plan["servo_angles"]))
            send_command(arduino, command, "ARM_OK")
            current_angles = plan["servo_angles"]
            time.sleep(2)
            try:
                measured, marker_std_mm = measure_gripper_after_move(cameras, base_reference)
            except RuntimeError as error:
                print("Gripper measurement failed:", error)
                continue
            row = {"hand_base_m": hand.tolist(), "hand_std_mm": hand_std_mm,
                   "plan": plan, "measured_gripper_base_m": measured.tolist(),
                   "marker_std_mm": marker_std_mm,
                   "gripper_prediction_error_mm": float(np.linalg.norm(measured - predicted) * 1000),
                   "measured_hand_distance_mm": float(np.linalg.norm(measured - hand) * 1000)}
            results.append(row)
            print("Measured gripper [cm]:", np.round(measured * 100, 1))
            print("Prediction error [mm]:", round(row["gripper_prediction_error_mm"], 1))

    except KeyboardInterrupt:
        print("Follow test stopped")
    finally:
        if arduino is not None:
            try:
                from validate_robot_kinematics import send_command
                send_command(arduino, "STOP", "ARM_STOPPED")
            except Exception as error:
                print("STOP not confirmed:", error)
            arduino.close()
        for camera in cameras:
            camera["hand_detector"].close()
            camera["pipeline"].stop()
        import cv2
        cv2.destroyAllWindows()
        if results:
            output = ROOT / "validation_results" / f"hand_follow_steps_{time.strftime('%Y%m%d_%H%M%S')}.json"
            output.parent.mkdir(exist_ok=True)
            output.write_text(json.dumps({
                "coordinate_frame": "base_marker_20",
                "model_sha256": hashlib.sha256((ROOT / "arm_kinematics_v2.json").read_bytes()).hexdigest(),
                "steps": results,
            }, indent=2))
            print("Saved:", output)


if __name__ == "__main__":
    main()
