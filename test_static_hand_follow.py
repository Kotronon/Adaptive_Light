"""Diagnostic: move the gripper near a captured hand; does not aim a light."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from inverse_robot_kinematics_v2 import solve_inverse_v2
from marker_base_frame import point_in_base_frame
from workspace import WORKSPACE_FILE, load_workspace, project_hand_to_workspace


ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "arm_kinematics_v2.json"
CAMERA_FILE = ROOT / "camera_extrinsics.json"


def marker_pose_in_board(camera, marker_id):
    import cv2
    from arm_marker_calibration import detect_markers, marker_pose

    if camera["last_image"] is None or camera["K"] is None:
        return None
    corners = detect_markers(camera["last_image"], verbose=False).get(marker_id)
    if corners is None:
        return None
    pose = marker_pose(corners, camera["K"], camera["D"])
    if pose is None:
        return None
    marker_rvec, marker_tvec = pose
    camera_from_board, _ = cv2.Rodrigues(camera["board_to_camera_rvec"])
    camera_from_marker, _ = cv2.Rodrigues(marker_rvec)
    rotation = camera_from_board.T @ camera_from_marker
    position = camera_from_board.T @ (
        marker_tvec - np.asarray(camera["board_to_camera_tvec"]).reshape(3)
    )
    return position, rotation


def average_base_reference(observations):
    positions = np.asarray([pose[0] for pose in observations])
    rotations = np.asarray([pose[1] for pose in observations])
    mean_rotation = rotations.mean(axis=0)
    u, _, vt = np.linalg.svd(mean_rotation)
    correction = np.diag([1, 1, np.linalg.det(u @ vt)])
    rotation = u @ correction @ vt
    angular_spread = [
        np.degrees(np.arccos(np.clip((np.trace(rotation.T @ item) - 1) / 2, -1, 1)))
        for item in rotations
    ]
    std_mm = float(np.linalg.norm(positions.std(axis=0)) * 1000)
    if std_mm > 15 or max(angular_spread) > 15:
        raise RuntimeError(
            f"Base marker 20 unstable: {std_mm:.1f} mm, "
            f"{max(angular_spread):.1f} deg"
        )
    return {"position": np.median(positions, axis=0).tolist(),
            "rotation": rotation.tolist(), "std_mm": std_mm}


def capture_stationary_hand(cameras, initialize_controls=True):
    import cv2
    import hand_tracking as tracking

    if not tracking.load_camera_calibration(cameras):
        raise RuntimeError("Camera calibration missing; run hand_tracking.py and press c")
    if not WORKSPACE_FILE.exists():
        raise RuntimeError("Calibrate yellow-tape hand workspace first with calibrate_workspace.py")
    workspace = load_workspace()
    if initialize_controls:
        tracking.initialize_hsv_controls()
    base_observations = []
    base_camera = None
    base_reference = None
    base_source = "live"
    calibration_hash = hashlib.sha256(CAMERA_FILE.read_bytes()).hexdigest()
    if workspace.get("camera_extrinsics_sha256") == calibration_hash:
        saved_reference = workspace.get("base_reference_board_frame")
        if saved_reference is not None:
            # Validate the saved pose before using it with this camera calibration.
            point_in_base_frame([0.0, 0.0, 0.0], saved_reference)
            base_reference = saved_reference
            base_source = "workspace calibration"
            print("Using base marker 20 reference saved with workspace calibration")
    hand_observations = []
    capture_started = None

    if base_reference is None:
        print("Camera calibration changed: show fixed marker 20 to a camera")
    print("Hold hand still inside yellow area and press SPACE; q quits.")
    while True:
        for camera in cameras:
            tracking.process_camera(camera)
            if camera["board_to_camera_rvec"] is not None:
                camera["rvec"] = camera["board_to_camera_rvec"]
                camera["tvec"] = camera["board_to_camera_tvec"]

        if base_reference is None:
            for camera in cameras:
                if base_camera is not None and camera["name"] != base_camera:
                    continue
                pose = marker_pose_in_board(camera, 20)
                if pose is not None:
                    base_camera = camera["name"]
                    base_observations.append(pose)
                    break
            if len(base_observations) >= 20:
                try:
                    base_reference = average_base_reference(base_observations)
                    base_source = "live"
                    print("Base marker 20 ready; std:", round(base_reference["std_mm"], 1), "mm")
                except RuntimeError as error:
                    print(error)
                    base_observations.clear()
                    base_camera = None

        valid_cameras = [camera for camera in cameras if camera["display_valid"]]
        hand_board = tracking.fuse_world_positions(valid_cameras)
        hand_base = (
            point_in_base_frame(hand_board, base_reference)
            if hand_board is not None and base_reference is not None else None
        )
        hand_inside = (
            project_hand_to_workspace(hand_base, workspace)[1]
            if hand_base is not None else False
        )

        image = next((c["last_image"] for c in cameras if c["last_image"] is not None), None)
        if image is not None:
            view = image.copy()
            status = (
                f"Base 20 ready ({base_source})"
                if base_reference is not None else "Show base marker 20"
            )
            cv2.putText(view, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, (0, 255, 0) if base_reference else (0, 0, 255), 2)
            if hand_base is not None:
                cv2.putText(view, f"Hand base [cm]: {np.round(hand_base * 100, 1)}",
                            (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.putText(view, "HAND INSIDE WORKSPACE" if hand_inside else "HAND OUTSIDE WORKSPACE",
                            (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (0, 255, 0) if hand_inside else (0, 0, 255), 2)
            cv2.putText(view, "SPACE: capture still hand  |  Q: quit",
                        (20, view.shape[0] - 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2)
            cv2.imshow("Static hand target", view)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            raise KeyboardInterrupt
        if key == 32 and hand_inside:
            hand_observations.clear()
            capture_started = time.monotonic()
            print("Capturing stationary hand...")

        if capture_started is not None:
            if hand_base is not None and hand_inside:
                hand_observations.append(hand_base)
            elif hand_base is not None:
                print("Hand left yellow-tape workspace; capture cancelled")
                hand_observations.clear()
                capture_started = None
            if capture_started is None:
                continue
            if len(hand_observations) >= 20:
                points = np.asarray(hand_observations)
                std_mm = float(np.linalg.norm(points.std(axis=0)) * 1000)
                if std_mm <= 15:
                    hand = np.median(points, axis=0)
                    print("Hand captured in base marker 20 frame [cm]:", np.round(hand * 100, 2))
                    return hand, base_reference, std_mm
                print(f"Hand unstable ({std_mm:.1f} mm); hold still and press SPACE again")
                capture_started = None
            elif time.monotonic() - capture_started > 5:
                print("Hand tracking lost; press SPACE again")
                hand_observations.clear()
                capture_started = None


def measure_gripper_after_move(cameras, base_reference):
    import cv2
    from arm_marker_calibration import acquire_marker_positions

    def show_marker(camera, image, corners):
        status = "Marker 22: TRACKING" if 22 in corners else "Marker 22: NOT DETECTED"
        cv2.putText(image, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (0, 255, 0) if 22 in corners else (0, 0, 255), 2)
        cv2.imshow("Static hand target", image)
        cv2.waitKey(1)

    poses = acquire_marker_positions(cameras, on_frame=show_marker, verbose=False)
    gripper = poses.get("gripper_light")
    if gripper is None:
        raise RuntimeError("Marker 22 not detected after movement")
    std_mm = float(np.linalg.norm(gripper["std_m"]) * 1000)
    if std_mm > 15 or gripper["num_measurements"] < 10:
        raise RuntimeError(f"Marker 22 measurement unreliable: std {std_mm:.1f} mm")
    return point_in_base_frame(gripper["position"], base_reference), std_mm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hand-base", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="Synthetic hand position in meters for a no-hardware planning check")
    parser.add_argument("--offset-base", nargs=3, type=float, metavar=("DX", "DY", "DZ"),
                        help="Desired gripper-marker offset from the hand, in meters")
    parser.add_argument("--execute", action="store_true", help="Allow one manually confirmed arm movement")
    parser.add_argument("--port", default="/dev/cu.usbmodem21201")
    parser.add_argument("--max-target-error-mm", type=float, default=30.0)
    parser.add_argument("--min-hand-distance-mm", type=float, default=150.0)
    args = parser.parse_args()

    print("Diagnostic gripper-position test only; light aiming needs a measured emitter pose and work surface.")

    if args.execute and (args.hand_base is not None or args.offset_base is None):
        parser.error("--execute requires camera hand capture and --offset-base")

    cameras = None
    try:
        if args.hand_base is None:
            import hand_tracking as tracking
            _, cameras = tracking.initialize_cameras()
            hand, base_reference, hand_std_mm = capture_stationary_hand(cameras)
        else:
            hand = np.asarray(args.hand_base)
            base_reference = None
            hand_std_mm = None

        inside_workspace = False
        if WORKSPACE_FILE.exists():
            hand_projection, inside_workspace = project_hand_to_workspace(
                hand, load_workspace()
            )
            print("Hand projection on table in base marker 20 [cm]:",
                  np.round(hand_projection * 100, 2))
            print("Hand inside yellow-tape tracking area:", inside_workspace)
        elif args.execute:
            raise RuntimeError("Calibrate yellow-tape workspace first with calibrate_workspace.py")

        if args.offset_base is None:
            print("Hand position [cm]:", np.round(hand * 100, 2))
            print("Provide --offset-base DX DY DZ to plan a gripper target")
            return

        target = hand + np.asarray(args.offset_base)
        plan = solve_inverse_v2(target)
        predicted = np.asarray(plan["predicted_position_base_m"])
        distance_mm = float(np.linalg.norm(predicted - hand) * 1000)
        print("Hand base [cm]:", np.round(hand * 100, 2))
        print("Target base [cm]:", np.round(target * 100, 2))
        print("Nearest measured pose:", plan["pose_index"], plan["servo_angles"])
        print("Predicted gripper base [cm]:", np.round(predicted * 100, 2))
        print(f"Target error: {plan['predicted_target_error_mm']:.1f} mm; hand distance: {distance_mm:.1f} mm")

        if not args.execute:
            return
        if not inside_workspace:
            raise RuntimeError("Hand projects outside yellow-tape workspace")
        if plan["predicted_target_error_mm"] > args.max_target_error_mm:
            raise RuntimeError("No measured pose close enough to hand target")
        if distance_mm < args.min_hand_distance_mm:
            raise RuntimeError("Predicted gripper position too close to hand")

        import serial
        from validate_robot_kinematics import send_command

        if input("Type START to move robot to HOME: ").strip() != "START":
            return
        with serial.Serial(args.port, 115200, timeout=0.5) as arduino:
            time.sleep(3)
            send_command(arduino, "PING", "PONG")
            try:
                send_command(arduino, "HOME", "ARM HOME")
                if input("Remove hand from arm workspace and check path. [m] Move once, [q] Quit: ").strip().lower() != "m":
                    return
                command = "ARM," + ",".join(map(str, plan["servo_angles"]))
                send_command(arduino, command, "ARM_OK")
                time.sleep(2)
                measured, marker_std_mm = measure_gripper_after_move(cameras, base_reference)
                report = {
                    "coordinate_frame": "base_marker_20",
                    "model_sha256": hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest(),
                    "camera_extrinsics_sha256": hashlib.sha256(CAMERA_FILE.read_bytes()).hexdigest(),
                    "base_reference_board_frame": base_reference,
                    "hand_position_base_m": hand.tolist(),
                    "hand_std_mm": hand_std_mm,
                    "target_position_base_m": target.tolist(),
                    "plan": plan,
                    "measured_gripper_base_m": measured.tolist(),
                    "marker_std_mm": marker_std_mm,
                    "measured_target_error_mm": float(np.linalg.norm(measured - target) * 1000),
                    "prediction_error_mm": float(np.linalg.norm(measured - predicted) * 1000),
                }
                output = ROOT / "validation_results" / f"static_hand_{time.strftime('%Y%m%d_%H%M%S')}.json"
                output.parent.mkdir(exist_ok=True)
                output.write_text(json.dumps(report, indent=2))
                print("Measured target error [mm]:", round(report["measured_target_error_mm"], 1))
                print("Prediction error [mm]:", round(report["prediction_error_mm"], 1))
                print("Saved:", output)
            finally:
                try:
                    send_command(arduino, "STOP", "ARM_STOPPED")
                except Exception as error:
                    print("STOP not confirmed:", error)
    except KeyboardInterrupt:
        print("Test cancelled")
    finally:
        if cameras is not None:
            import cv2
            for camera in cameras:
                camera["hand_detector"].close()
                camera["pipeline"].stop()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
