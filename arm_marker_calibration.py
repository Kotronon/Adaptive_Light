"""
Arm marker calibration for the Braccio TinkerKit.

Markers:
- ID 20: fixed base marker
- ID 21: wrist marker
- ID 22: gripper/light marker

Marker length: 60 mm
"""

import cv2
import json
import time
import serial
import numpy as np
from pathlib import Path

from pyorbbecsdk import Context, Pipeline, Config, OBSensorType, OBFormat, AlignFilter, OBStreamType

MARKER_LENGTH_M = 0.060
MARKER_IDS = {20: "base", 21: "wrist", 22: "gripper_light"}
CALIBRATION_FILE = Path(__file__).with_name("arm_marker_calibration.json")
MIXED_CALIBRATION_FILE = Path(__file__).with_name("arm_marker_calibration_mixed.json")
CAMERA_FILE = Path(__file__).with_name("camera_extrinsics.json")
SERIAL_PORT = "/dev/cu.usbmodem21201"
SERIAL_BAUD = 115200

FRAMES_PER_SAMPLE = 30
MIN_VALID_FRAMES = 10
SETTLE_TIME = 1.0
REQUIRED_MARKERS = {"wrist", "gripper_light"}

GRIPPER_CALIBRATION = 73

HOME_ANGLES = (90, 90, 90, 90, 90, GRIPPER_CALIBRATION)

CALIBRATION_POSES = [
    # Neutral reference
    (90, 90, 90, 90, 90, GRIPPER_CALIBRATION),

    # Mixed front-left / front-right poses
    (75, 75, 105, 75, 75, GRIPPER_CALIBRATION),
    (105, 75, 105, 75, 105, GRIPPER_CALIBRATION),
    (75, 105, 75, 105, 75, GRIPPER_CALIBRATION),
    (105, 105, 75, 105, 105, GRIPPER_CALIBRATION),

    # Mixed vertical range
    (75, 75, 75, 75, 90, GRIPPER_CALIBRATION),
    (105, 75, 75, 105, 90, GRIPPER_CALIBRATION),
    (75, 105, 105, 75, 90, GRIPPER_CALIBRATION),
    (105, 105, 105, 105, 90, GRIPPER_CALIBRATION),

    # Mixed wrist orientations
    (75, 90, 105, 75, 105, GRIPPER_CALIBRATION),
    (105, 90, 105, 105, 75, GRIPPER_CALIBRATION),
    (75, 90, 75, 105, 105, GRIPPER_CALIBRATION),
    (105, 90, 75, 75, 75, GRIPPER_CALIBRATION),

    # Mixed shoulder/elbow combinations
    (75, 75, 75, 90, 105, GRIPPER_CALIBRATION),
    (105, 75, 75, 90, 75, GRIPPER_CALIBRATION),
    (75, 105, 105, 90, 75, GRIPPER_CALIBRATION),
    (105, 105, 105, 90, 105, GRIPPER_CALIBRATION),

    # Reachable diagonal combinations
    (75, 75, 105, 105, 75, GRIPPER_CALIBRATION),
    (105, 75, 105, 75, 105, GRIPPER_CALIBRATION),
    (75, 105, 75, 75, 105, GRIPPER_CALIBRATION),
    (105, 105, 75, 105, 75, GRIPPER_CALIBRATION),

    # Large base motion with small joint changes
    (75, 90, 105, 75, 90, GRIPPER_CALIBRATION),
    (90, 75, 105, 90, 75, GRIPPER_CALIBRATION),
    (105, 90, 105, 105, 90, GRIPPER_CALIBRATION),

    # Final neutral reference
    (90, 90, 90, 90, 90, GRIPPER_CALIBRATION),

    # Additional mixed 3D poses
    (60, 65, 65, 75, 75, GRIPPER_CALIBRATION),
    (60, 65, 105, 95, 105, GRIPPER_CALIBRATION),
    (60, 115, 65, 75, 105, GRIPPER_CALIBRATION),
    (60, 115, 105, 105, 75, GRIPPER_CALIBRATION),

    (120, 65, 65, 105, 75, GRIPPER_CALIBRATION),
    (120, 65, 105, 75, 105, GRIPPER_CALIBRATION),
    (120, 115, 65, 105, 105, GRIPPER_CALIBRATION),
    (120, 115, 105, 75, 75, GRIPPER_CALIBRATION),

    (75, 65, 115, 65, 95, GRIPPER_CALIBRATION),
    (105, 65, 115, 115, 95, GRIPPER_CALIBRATION),
    (75, 115, 65, 115, 95, GRIPPER_CALIBRATION),
    (105, 115, 65, 65, 95, GRIPPER_CALIBRATION),

    (65, 75, 95, 65, 115, GRIPPER_CALIBRATION),
    (115, 75, 95, 115, 65, GRIPPER_CALIBRATION),
    (65, 105, 95, 115, 65, GRIPPER_CALIBRATION),
    (115, 105, 95, 65, 115, GRIPPER_CALIBRATION),

    (70, 70, 100, 70, 110, GRIPPER_CALIBRATION),
    (110, 70, 100, 110, 70, GRIPPER_CALIBRATION),
    (70, 110, 80, 110, 70, GRIPPER_CALIBRATION),
    (110, 110, 80, 70, 110, GRIPPER_CALIBRATION),

    (80, 65, 95, 70, 100, GRIPPER_CALIBRATION),
    (100, 65, 95, 110, 80, GRIPPER_CALIBRATION),
    (80, 115, 85, 110, 80, GRIPPER_CALIBRATION),
    (100, 115, 85, 70, 100, GRIPPER_CALIBRATION),

    (65, 85, 105, 85, 65, GRIPPER_CALIBRATION),
    (115, 85, 105, 95, 115, GRIPPER_CALIBRATION),
    (65, 95, 85, 95, 115, GRIPPER_CALIBRATION),
    (115, 95, 85, 85, 65, GRIPPER_CALIBRATION),

    (80, 80, 110, 80, 110, GRIPPER_CALIBRATION),
    (100, 100, 70, 100, 70, GRIPPER_CALIBRATION),
]

def average_rotations(rotations):
    R_mean = np.mean(rotations, axis=0)

    U, _, Vt = np.linalg.svd(R_mean)

    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(U @ Vt)

    return U @ correction @ Vt

def frame_to_bgr(frame):
    data = np.frombuffer(frame.get_data(), dtype=np.uint8)
    height = frame.get_height()
    width = frame.get_width()
    fmt = frame.get_format()

    if fmt == OBFormat.MJPG:
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    if fmt == OBFormat.RGB:
        image = data.reshape(height, width, 3)
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if fmt == OBFormat.BGR:
        return data.reshape(height, width, 3).copy()
    if fmt == OBFormat.YUYV:
        image = data.reshape(height, width, 2)
        return cv2.cvtColor(image, cv2.COLOR_YUV2BGR_YUY2)
    if fmt == OBFormat.UYVY:
        image = data.reshape(height, width, 2)
        return cv2.cvtColor(image, cv2.COLOR_UYVY2BGR_UYVY)

    return None


def initialize_cameras():
    context = Context()
    context.enable_net_device_enumeration(True)
    devices = context.query_devices()
    count = devices.get_count()

    cameras = []
    for index in range(count):
        name = f"Camera {index + 1}"
        device = devices.get_device_by_index(index)
        pipeline = Pipeline(device)
        config = Config()

        color_profiles = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)

        color_profile = color_profiles.get_default_video_stream_profile()
        print(
            name,
            color_profile.get_width(),
            color_profile.get_height()
        )
        config.enable_stream(color_profile)

        pipeline.start(config)


        camera_param = pipeline.get_camera_param()
        intr = camera_param.rgb_intrinsic
        dist = camera_param.rgb_distortion

        K = np.array([
            [intr.fx, 0, intr.cx],
            [0, intr.fy, intr.cy],
            [0, 0, 1],
        ], dtype=np.float64)
        D = np.array([
            dist.k1, dist.k2, dist.p1, dist.p2,
            dist.k3, dist.k4, dist.k5, dist.k6,
        ], dtype=np.float64)

        cameras.append({
            "name": name,
            "pipeline": pipeline,
            "K": K,
            "D": D,
        })

    return context, cameras


def load_camera_poses(cameras):
    if not CAMERA_FILE.exists():
        return False

    data = json.loads(CAMERA_FILE.read_text(encoding="utf-8"))
    poses = data.get("cameras", {})

    loaded = 0
    for camera in cameras:
        pose = poses.get(camera["name"])
        if pose is None:
            continue
        camera["rvec"] = np.asarray(pose["rotation"], dtype=np.float64)
        camera["tvec"] = np.asarray(pose["translation"], dtype=np.float64)
        loaded += 1

    return loaded == len(cameras)




def detect_markers(image, verbose=True):

    dictionary = cv2.aruco.getPredefinedDictionary(
        cv2.aruco.DICT_4X4_50
    )

    parameters = cv2.aruco.DetectorParameters()

    # Improve detection of small markers
    parameters.minMarkerPerimeterRate = 0.015

    # Adaptive thresholding
    parameters.adaptiveThreshWinSizeMin = 3
    parameters.adaptiveThreshWinSizeMax = 53
    parameters.adaptiveThreshWinSizeStep = 4

    # Improve corner accuracy
    parameters.cornerRefinementMethod = (
        cv2.aruco.CORNER_REFINE_SUBPIX
    )

    detector = cv2.aruco.ArucoDetector(
        dictionary,
        parameters
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Improve local contrast
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    # Upscale image
    scale = 2.0

    enlarged = cv2.resize(
        enhanced,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    corners, ids, rejected = detector.detectMarkers(
        enlarged
    )
    if verbose:
        if ids is not None:
            print("Detected marker IDs:", ids.flatten().tolist())
        else:
            print("No markers detected")
        
    if ids is None:
        return {}

    marker_corners = {}

    for marker_id, marker_corner in zip(
        ids.flatten(), corners
    ):

        marker_corners[int(marker_id)] = (
            marker_corner.astype(np.float64) / scale
        )

    if verbose:
        print("Detected IDs:", list(marker_corners.keys()))

    return marker_corners


def marker_pose(corners, K, D):
    object_points = np.array([
        [-MARKER_LENGTH_M / 2,  MARKER_LENGTH_M / 2, 0.0],
        [ MARKER_LENGTH_M / 2,  MARKER_LENGTH_M / 2, 0.0],
        [ MARKER_LENGTH_M / 2, -MARKER_LENGTH_M / 2, 0.0],
        [-MARKER_LENGTH_M / 2, -MARKER_LENGTH_M / 2, 0.0],
    ], dtype=np.float64)

    solved, rvec, tvec = cv2.solvePnP(
        object_points,
        corners.reshape(4, 2),
        K,
        D,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if not solved:
        return None

    return rvec.reshape(3), tvec.reshape(3)

def marker_to_world(rvec, tvec, camera):
    R_camera, _ = cv2.Rodrigues(camera["rvec"])
    R_marker, _ = cv2.Rodrigues(rvec)

    t_camera = camera["tvec"].reshape(3)
    t_marker = tvec.reshape(3)

    R_world = R_camera.T @ R_marker
    t_world = R_camera.T @ (t_marker - t_camera)

    return R_world, t_world


def acquire_marker_positions(cameras, on_frame=None, verbose=True):

    measurements = {
        role: {
            "positions": [],
            "rotations": [],
            "per_camera": {}
        }
        for role in MARKER_IDS.values()
    }

    for _ in range(FRAMES_PER_SAMPLE):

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

            marker_corners = detect_markers(image, verbose=verbose)
            
            # Visualize ALL detected markers
            for marker_id, corners in marker_corners.items():

                cv2.aruco.drawDetectedMarkers(
                    image,
                    [corners.astype(np.float32).reshape(1, 4, 2)],
                    np.array([[marker_id]], dtype=np.int32)
                )

                x, y = corners.reshape(4, 2).mean(axis=0).astype(int)

                cv2.putText(
                    image,
                    f"ID: {marker_id}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            if on_frame is not None:
                on_frame(camera, image, marker_corners)

            for marker_id, role in MARKER_IDS.items():

                if marker_id not in marker_corners:
                    continue

                pose = marker_pose(
                    marker_corners[marker_id],
                    camera["K"],
                    camera["D"],
                )

                if pose is None:
                    continue

                rvec, tvec = pose

                R_world, t_world = marker_to_world(
                    rvec,
                    tvec,
                    camera
                )

                measurements[role]["positions"].append(t_world)
                measurements[role]["rotations"].append(R_world)

                camera_name = camera["name"]

                measurements[role]["per_camera"].setdefault(
                    camera_name, []
                ).append(t_world)

    averaged = {}

    for role, data in measurements.items():

        positions = data["positions"]
        rotations = data["rotations"]

        if len(positions) < MIN_VALID_FRAMES:
            continue

        averaged[role] = {
            "position": np.median(positions, axis=0),
            "rotation": average_rotations(rotations),
            "std_m": np.std(positions, axis=0),
            "num_measurements": len(positions),
            "per_camera": {
                name: {
                    "position": np.median(points, axis=0).tolist(),
                    "num_measurements": len(points)
                }
                for name, points in data["per_camera"].items()
            }
        }


    return averaged


def save_calibration(samples):
    data = {
        "marker_length_m": MARKER_LENGTH_M,
        "marker_roles": {
            str(marker_id): role
            for marker_id, role in MARKER_IDS.items()
        },
        "samples": samples,
    }

    if CALIBRATION_FILE.exists():
        backup = Path(str(CALIBRATION_FILE).replace(
            ".json",
            "_backup_mixed.json",
        ))
        backup.write_text(
            CALIBRATION_FILE.read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    MIXED_CALIBRATION_FILE.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )
    print("Mixed arm calibration saved:", MIXED_CALIBRATION_FILE)

def send_command(arduino, command, expected, timeout=20):

    arduino.write((command + "\n").encode())
    arduino.flush()

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:

        response = arduino.readline().decode(
            errors="replace"
        ).strip()

        if not response:
            continue

        print("Arduino:", response)

        if response == expected:
            return

        if response.startswith((
            "ARM_DISABLED",
            "ARM_BAD",
            "ARM_OUT_OF_LIMIT",
            "UNKNOWN_COMMAND"
        )):
            raise RuntimeError(response)

    raise TimeoutError(
        f"No response for command: {command}"
    )


def move_arm(arduino, angles):

    command = "ARM," + ",".join(
        map(str, angles)
    )

    print(f"\nMoving arm to: {angles}")

    send_command(
        arduino,
        command,
        "ARM_OK"
    )

    time.sleep(SETTLE_TIME)

    print("Arm ready for calibration")
    
def show_calibration_preview(cameras, index, angles):

    visible_markers = set()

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

        for marker_id, role in MARKER_IDS.items():

            if marker_id not in marker_corners:
                continue

            visible_markers.add(marker_id)

            corners = marker_corners[marker_id]

            cv2.aruco.drawDetectedMarkers(
                image,
                [corners.astype(np.float32).reshape(1, 4, 2)],
                np.array([[marker_id]], dtype=np.int32)
            )

            pose = marker_pose(
                corners,
                camera["K"],
                camera["D"]
            )

            if pose is None:
                continue

            rvec, tvec = pose

            cv2.drawFrameAxes(
                image,
                camera["K"],
                camera["D"],
                rvec,
                tvec,
                MARKER_LENGTH_M / 2
            )

            center = corners.reshape(4, 2).mean(axis=0)
            x, y = center.astype(int)

            cv2.putText(
                image,
                role,
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        cv2.putText(
            image,
            f"Pose {index + 1}/{len(CALIBRATION_POSES)}",
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            image,
            str(angles),
            (15, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        for row, (marker_id, role) in enumerate(
            MARKER_IDS.items()
        ):

            detected = marker_id in marker_corners

            color = (
                (0, 255, 0) if detected
                else (0, 0, 255)
            )

            status = "OK" if detected else "MISSING"

            cv2.putText(
                image,
                f"{marker_id} {role}: {status}",
                (15, 80 + row * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1
            )

        cv2.putText(
            image,
            "C: Capture | R: Repeat | S: Skip | H: Home | Q: Quit",
            (10, image.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1
        )

        cv2.imshow(camera["name"], image)

    return visible_markers

def main():
    fixed_base_pose = None
    context, cameras = initialize_cameras()

    all_points = []
    pose_index = 0
    arduino = None

    try:

        if not cameras:
            raise RuntimeError("No cameras found")

        if not load_camera_poses(cameras):
            raise RuntimeError(
                "Camera calibration missing or incomplete"
            )

        print(f"Connected cameras: {len(cameras)}")

        input(
            "Check robot clearance. "
            "Press Enter to connect Arduino: "
        )

        arduino = serial.Serial(
            SERIAL_PORT,
            SERIAL_BAUD,
            timeout=0.5
        )

        time.sleep(3)
        arduino.reset_input_buffer()

        send_command(
            arduino,
            "PING",
            "PONG"
        )

        send_command(
            arduino,
            "HOME",
            "ARM HOME"
        )

        print("\nCalibration controls:")
        print("C - Capture and next pose")
        print("R - Repeat current pose")
        print("S - Skip current pose")
        print("H - Home")
        print("Q - Quit")

        move_arm(
            arduino,
            CALIBRATION_POSES[pose_index]
        )

        while pose_index < len(CALIBRATION_POSES):

            angles = CALIBRATION_POSES[pose_index]

            visible = show_calibration_preview(
                cameras,
                pose_index,
                angles
            )

            key = chr(cv2.waitKey(1) & 0xFF).lower()

            # Quit
            if key == "q":
                break

            # Repeat current position
            elif key == "r":

                move_arm(arduino, angles)

            # Home position
            elif key == "h":

                send_command(
                    arduino,
                    "HOME",
                    "ARM HOME"
                )

                # Return to current calibration pose
                move_arm(arduino, angles)

            # Skip current position
            elif key == "s":

                print(f"Skipping pose {pose_index + 1}")

                pose_index += 1

                if pose_index < len(CALIBRATION_POSES):

                    move_arm(
                        arduino,
                        CALIBRATION_POSES[pose_index]
                    )

            # Capture calibration measurement
            elif key == "c":

               

                print("\nCapturing marker measurements...")

                try:
                    poses = acquire_marker_positions(cameras)

                    # Store fixed base marker once
                    if "base" in poses and fixed_base_pose is None:
                        fixed_base_pose = poses["base"]
                        print("Fixed base marker calibrated.")

                    # Ensure that the base reference exists
                    if fixed_base_pose is None:
                        print("Base marker not calibrated yet.")
                        continue

                    # Reuse the fixed base reference
                    poses["base"] = fixed_base_pose

                    # At least one moving marker is required
                    if not REQUIRED_MARKERS.intersection(poses):
                        print("No moving markers detected.")
                        continue

                    missing = REQUIRED_MARKERS - set(poses)

                    if missing:
                        print("Saving partial measurement.")
                        print("Missing:", sorted(missing))

                except RuntimeError as error:
                    print("Capture failed:", error)
                    print("Adjust visibility and press C again")
                    continue

                sample = {
                    "pose_index": pose_index,

                    "servo_angles": list(angles),

                    "timestamp": time.time(),

                    "world_poses": {
                        role: {
                            "position_m":
                                pose["position"].tolist(),

                            "rotation":
                                pose["rotation"].tolist(),

                            "std_m":
                                pose["std_m"].tolist(),

                            "num_measurements":
                                pose["num_measurements"],

                            "per_camera":
                                pose["per_camera"]
                        }
                        for role, pose in poses.items()
                    }
                }

                all_points.append(sample)

                # Save immediately
                save_calibration(all_points)

                print(
                    f"\nPose {pose_index + 1} saved"
                )

                for role, pose in poses.items():

                    print(
                        f"{role}:",
                        pose["position"].round(4),
                        "m"
                    )

                    print(
                        "  Std [mm]:",
                        (pose["std_m"] * 1000).round(2)
                    )

                    print(
                        "  Measurements:",
                        pose["num_measurements"]
                    )

                # Move to next calibration pose
                pose_index += 1

                if pose_index < len(CALIBRATION_POSES):

                    move_arm(
                        arduino,
                        CALIBRATION_POSES[pose_index]
                    )

        print("\nCalibration sequence finished.")
        print(f"Captured samples: {len(all_points)}")

    except KeyboardInterrupt:

        print("\nCalibration interrupted.")

    finally:

        if all_points:
            save_calibration(all_points)

        if arduino is not None:

            try:

                send_command(
                    arduino,
                    "STOP",
                    "ARM STOPPED"
                )

            except Exception as error:

                print("STOP failed:", error)

            finally:

                arduino.close()

        for camera in cameras:

            try:
                camera["pipeline"].stop()
            except Exception as error:
                print(error)

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
