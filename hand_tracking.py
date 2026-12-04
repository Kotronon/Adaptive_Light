"""
RGB-D Hand Marker Tracking
Orbbec Gemini 338Le

- Ethernet camera connection
- Depth-to-color alignment
- Interactive HSV segmentation
- Robust depth estimation
- 3D position reconstruction
- Exponential moving average
- Live visualization

Press Q or ESC to quit.
Press R to reset position smoothing.
Press S to save HSV settings.
Press C to calibrate the cameras with the ChArUco board.
"""

import cv2
import numpy as np
import time
import json
from pathlib import Path

from pyorbbecsdk import (
    Context,
    Pipeline,
    Config,
    OBSensorType,
    OBStreamType,
    OBFormat,
    AlignFilter,
)

from hand_detector import HandDetector
from charuco_calibration import (
    calibrate_cameras,
    camera_to_board,
    load_camera_calibration,
    project_board_point,
)
from visualization import (
    draw_landmarks,
    draw_marker,
    HSV_WINDOW,
)

# ============================================================
# CONFIGURATION
# ============================================================

HSV_FILE = Path(__file__).with_name("hsv_config.json")

HSV_DEFAULT = [90, 50, 20, 140, 255, 255]

MIN_MARKER_AREA = 80
MAX_MARKER_AREA = float("inf")
MIN_GLOVE_SCORE = 0.55
MAX_HAND_ASSOCIATION_JUMP_FRACTION = 0.16
HAND_ASSOCIATION_MARGIN_FRACTION = 0.03
MAX_MISSED_HAND_FRAMES = 30
MAX_POSITION_HOLD_FRAMES = 15
MAX_WORLD_ASSOCIATION_DISTANCE_M = 0.18

MIN_DEPTH_MM = 250
MAX_DEPTH_MM = 3000

MIN_VALID_DEPTH_PIXELS = 10

ALPHA = 0.3

PRINT_INTERVAL = 0.2

KERNEL = np.ones((3, 3), np.uint8)


# ============================================================
# CAMERA INITIALIZATION
# ============================================================



def initialize_camera(device):

    info = device.get_device_info()

    print("Camera:", info.get_name())
    print("Firmware:", info.get_firmware_version())

    pipeline = Pipeline(device)
    config = Config()

    color_profiles = pipeline.get_stream_profile_list(
        OBSensorType.COLOR_SENSOR
    )

    color_profile = (
        color_profiles.get_default_video_stream_profile()
    )

    depth_profiles = pipeline.get_stream_profile_list(
        OBSensorType.DEPTH_SENSOR
    )

    depth_profile = (
        depth_profiles.get_default_video_stream_profile()
    )

    config.enable_stream(color_profile)
    config.enable_stream(depth_profile)

    pipeline.enable_frame_sync()
    pipeline.start(config)

    align_filter = AlignFilter(
        align_to_stream=OBStreamType.COLOR_STREAM
    )

    print("RGB and depth streams started.")
    print("Depth-to-color alignment enabled.")

    return pipeline, align_filter


def initialize_cameras():

    ctx = Context()
    ctx.enable_net_device_enumeration(True)

    devices = ctx.query_devices()
    count = devices.get_count()

    print(f"Detected cameras: {count}")

    if count == 0:
        raise RuntimeError("No Orbbec camera found.")

    cameras = []

    for i in range(count):

        name = f"Camera {i + 1}"

        print(f"\nOpening camera {i + 1}/{count}")

        device = devices.get_device_by_index(i)

        print(f"{name} successfully opened")

        # Initialize pipeline only once per camera
        pipeline, align_filter = initialize_camera(device)

        cameras.append({
            "name": name,
            "device": device,
            "pipeline": pipeline,
            "align_filter": align_filter,
            "hand_detector": HandDetector(name),
            "smoothed_position": None,
            "K": None,
            "D": None,
            "board_to_camera_rvec": None,
            "board_to_camera_tvec": None,
            "world_position": None,
            "last_image": None,
            "last_palm": None,
            "missed_hand_frames": 0,
            "position_missed_frames": 0,
            "last_valid_position_time": None,
            "preferred_side": "left" if i == 0 else "right",
            "last_frame_time": time.monotonic(),
            "fps": 0.0,
            "last_print": 0.0,
            "display_hands": [],
            "display_marker": None,
            "display_mask": None,
            "display_status": "NO FRAME",
            "display_valid": False,
        })

    return ctx, cameras


# ============================================================
# RGB FRAME CONVERSION
# ============================================================

def frame_to_bgr(frame):

    data = np.frombuffer(
        frame.get_data(), dtype=np.uint8
    )

    width = frame.get_width()
    height = frame.get_height()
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
        return cv2.cvtColor(
            image, cv2.COLOR_YUV2BGR_YUY2
        )

    if fmt == OBFormat.UYVY:
        image = data.reshape(height, width, 2)
        return cv2.cvtColor(
            image, cv2.COLOR_YUV2BGR_UYVY
        )

    raise RuntimeError(
        f"Unsupported color format: {fmt}"
    )


# ============================================================
# HSV CONFIGURATION
# ============================================================

def nothing(value):
    pass


def load_hsv_settings():

    if HSV_FILE.exists():

        try:
            with open(HSV_FILE, "r") as file:
                values = json.load(file)["hsv"]

            limits = [179, 255, 255, 179, 255, 255]

            if (
                len(values) == 6
                and all(
                    isinstance(v, int) and 0 <= v <= limit
                    for v, limit in zip(values, limits)
                )
            ):
                return values

        except (ValueError, KeyError, TypeError, OSError):
            pass

    return HSV_DEFAULT.copy()


def initialize_hsv_controls():

    values = load_hsv_settings()

    cv2.namedWindow(HSV_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(HSV_WINDOW, 960, 720)

    names = [
        "H min", "S min", "V min",
        "H max", "S max", "V max"
    ]

    limits = [
        179, 255, 255,
        179, 255, 255
    ]

    for name, value, limit in zip(
        names, values, limits
    ):
        cv2.createTrackbar(
            name,
            HSV_WINDOW,
            value,
            limit,
            nothing
        )


def get_hsv_settings():

    names = [
        "H min", "S min", "V min",
        "H max", "S max", "V max"
    ]

    values = [
        cv2.getTrackbarPos(name, HSV_WINDOW)
        for name in names
    ]

    lower = np.array(values[:3], dtype=np.uint8)
    upper = np.array(values[3:], dtype=np.uint8)

    return lower, upper


def save_hsv_settings():

    lower, upper = get_hsv_settings()

    values = lower.tolist() + upper.tolist()

    with open(HSV_FILE, "w") as file:
        json.dump({"hsv": values}, file, indent=4)

    print("HSV settings saved:", HSV_FILE)


# ============================================================
# COLOR MARKER DETECTION
# ============================================================

def get_palm_center(points):

    palm_indices = [0, 5, 9, 13, 17]

    palm_center = np.mean(
        points[palm_indices],
        axis=0
    )

    return tuple(map(int, np.round(palm_center)))



def detect_marker(image, hands, camera_name, last_palm=None, preferred_side=None):

    hsv = cv2.cvtColor(
        image, cv2.COLOR_BGR2HSV
    )
    

    lower, upper = get_hsv_settings()

    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((5, 5), np.uint8),
    )
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        KERNEL,
    )

    # No anatomical hand detected
    if not hands:
        return None, mask, "NO HAND LANDMARKS"

    # Score each hand separately so another glove cannot steal its contour.
    valid_hands = []
    for points in hands:
        points = np.asarray(points, dtype=np.int32)
        score = glove_score(points, mask)
        if score >= MIN_GLOVE_SCORE:
            valid_hands.append((score, points, get_palm_center(points)))

    # No blue glove detected
    if not valid_hands:
        return None, mask, "NO BLUE HAND LANDMARKS"

    if last_palm is not None:
        max_jump = (
            MAX_HAND_ASSOCIATION_JUMP_FRACTION
            * np.hypot(mask.shape[1], mask.shape[0])
        )
        distances = [
            (
                np.linalg.norm(
                    np.asarray(candidate[2]) - np.asarray(last_palm)
                ),
                candidate,
            )
            for candidate in valid_hands
        ]
        nearby_hands = [
            item for item in distances if item[0] <= max_jump
        ]
        if not nearby_hands:
            return None, mask, "PREVIOUS HAND NOT FOUND"
        nearby_hands.sort(key=lambda item: item[0])
        ambiguity_margin = (
            HAND_ASSOCIATION_MARGIN_FRACTION
            * np.hypot(mask.shape[1], mask.shape[0])
        )
        if (
            len(nearby_hands) > 1
            and nearby_hands[1][0] - nearby_hands[0][0]
            < ambiguity_margin
        ):
            return None, mask, "AMBIGUOUS HANDS - HOLDING TRACK"
        best_score, selected_hand, palm_center = nearby_hands[0][1]
    else:
        nearby_hands = []
        if preferred_side == "left":
            best_score, selected_hand, palm_center = min(
                valid_hands,
                key=lambda candidate: candidate[2][0],
            )
        elif preferred_side == "right":
            best_score, selected_hand, palm_center = max(
                valid_hands,
                key=lambda candidate: candidate[2][0],
            )
        else:
            best_score, selected_hand, palm_center = max(
                valid_hands,
                key=lambda candidate: candidate[0],
            )
    hand_mask = np.zeros_like(mask)
    hull = cv2.convexHull(selected_hand)
    cv2.fillConvexPoly(hand_mask, hull, 255)
    hand_mask = cv2.dilate(
        hand_mask,
        np.ones((13, 13), np.uint8),
    )

    hand_color_mask = cv2.bitwise_and(mask, hand_mask)
    hand_color_mask = cv2.morphologyEx(
        hand_color_mask,
        cv2.MORPH_CLOSE,
        np.ones((5, 5), np.uint8),
    )
    hand_color_mask = cv2.morphologyEx(
        hand_color_mask,
        cv2.MORPH_OPEN,
        KERNEL,
    )

    contours, _ = cv2.findContours(
        hand_color_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    valid_contours = [
        contour for contour in contours
        if MIN_MARKER_AREA
        <= cv2.contourArea(contour)
        <= MAX_MARKER_AREA
    ]

    if not valid_contours:
        return None, hand_color_mask, "NO BLUE GLOVE REGION"

    # Select largest blue object
    contour = max(
        valid_contours,
        key=cv2.contourArea
    )

    u, v = palm_center

    # Use all visible glove pixels for depth when the palm is occluded.
    marker_mask = cv2.erode(
        hand_color_mask,
        KERNEL,
        iterations=1,
    )
    if not np.any(marker_mask):
        marker_mask = hand_color_mask

    result = {
        "center": (u, v),
        "contour": contour,
        "mask": marker_mask,
        "area": cv2.contourArea(contour),
        "landmarks": selected_hand,
        "score": best_score,
    }

    return result, hand_color_mask, "GLOVE FOUND"

# ============================================================
# DEPTH PROCESSING
# ============================================================

def frame_to_depth(depth_frame):

    depth = np.frombuffer(
        depth_frame.get_data(),
        dtype=np.uint16
    ).reshape(
        depth_frame.get_height(),
        depth_frame.get_width()
    )

    depth_mm = (
        depth.astype(np.float32)
        * depth_frame.get_depth_scale()
    )

    return depth_mm


def estimate_depth(depth_mm, marker_mask):

    values = depth_mm[marker_mask > 0]

    total_count = len(values)

    if total_count == 0:
        return None, 0.0

    valid = values[
        (values >= MIN_DEPTH_MM)
        & (values <= MAX_DEPTH_MM)
    ]

    valid_fraction = len(valid) / total_count

    if (
        len(valid) < MIN_VALID_DEPTH_PIXELS
        or valid_fraction < 0.5
    ):
        return None, valid_fraction

    median_depth = float(np.median(valid))

    return median_depth, valid_fraction


# ============================================================
# CAMERA CALIBRATION PARAMETERS
# ============================================================

def get_intrinsics(camera_param):

    intr = camera_param.rgb_intrinsic
    dist = camera_param.rgb_distortion

    K = np.array([
        [intr.fx, 0, intr.cx],
        [0, intr.fy, intr.cy],
        [0, 0, 1]
    ], dtype=np.float64)

    D = np.array([
        dist.k1,
        dist.k2,
        dist.p1,
        dist.p2,
        dist.k3,
        dist.k4,
        dist.k5,
        dist.k6
    ], dtype=np.float64)

    print("RGB camera matrix:")
    print(K)

    return K, D


# ============================================================
# 3D RECONSTRUCTION
# ============================================================

def pixel_to_3d(u, v, depth_mm, K, D):

    pixel = np.array(
        [[[u, v]]],
        dtype=np.float64
    )

    normalized = cv2.undistortPoints(
        pixel, K, D
    )[0, 0]

    z = depth_mm / 1000.0

    x = normalized[0] * z
    y = normalized[1] * z

    return np.array([x, y, z])


def smooth_position(current, previous):

    if previous is None:
        return current.copy()

    return (
        ALPHA * current
        + (1.0 - ALPHA) * previous
    )


def fuse_world_positions(cameras, previous_position=None):

    observations = [
        (camera, camera["world_position"])
        for camera in cameras
        if camera["world_position"] is not None
    ]
    if not observations:
        return None

    primary_observation = next(
        (
            position
            for camera, position in observations
            if camera["name"] == "Camera 1"
        ),
        None,
    )
    if primary_observation is not None:
        reference = primary_observation
    elif previous_position is not None:
        reference = np.asarray(previous_position)
    else:
        reference = observations[0][1]
    associated = [
        position
        for _, position in observations
        if np.linalg.norm(position - reference)
        <= MAX_WORLD_ASSOCIATION_DISTANCE_M
    ]
    if not associated:
        return None

    return np.mean(associated, axis=0)


def glove_score(landmarks, hsv_mask):

    h, w = hsv_mask.shape[:2]

    scores = []
    radius = 3

    for x, y in landmarks:

        x, y = int(x), int(y)

        if not (0 <= x < w and 0 <= y < h):
            scores.append(0.0)
            continue

        x1 = max(0, x - radius)
        x2 = min(w, x + radius + 1)

        y1 = max(0, y - radius)
        y2 = min(h, y + radius + 1)

        patch = hsv_mask[y1:y2, x1:x2]

        blue_fraction = np.mean(patch > 0)

        scores.append(blue_fraction)

    visible_landmark_count = max(5, int(np.ceil(len(scores) * 0.7)))
    landmark_score = float(
        np.mean(
            np.sort(scores)[-visible_landmark_count:]
        )
    )

    # Additional palm color verification
    palm_mask = np.zeros_like(hsv_mask)

    palm_points = landmarks[[0, 5, 9, 13, 17]]
    palm_hull = cv2.convexHull(
        palm_points.astype(np.int32)
    )

    cv2.fillConvexPoly(
        palm_mask, palm_hull, 255
    )

    palm_pixels = hsv_mask[palm_mask > 0]

    if palm_pixels.size == 0:
        return 0.0

    palm_score = np.mean(palm_pixels > 0)

    combined_score = float(
        0.65 * landmark_score
        + 0.35 * palm_score
    )


    return combined_score

def process_camera(camera):

    name = camera["name"]
    camera["position_missed_frames"] += 1
    if camera["position_missed_frames"] > MAX_POSITION_HOLD_FRAMES:
        camera["smoothed_position"] = None
        camera["world_position"] = None
    camera["last_image"] = None
    camera["display_hands"] = []
    camera["display_marker"] = None
    camera["display_mask"] = None
    camera["display_status"] = "NO FRAME"
    camera["display_valid"] = False

    # ========================================================
    # FRAME ACQUISITION
    # ========================================================

    frames = camera["pipeline"].wait_for_frames(100)

    if frames is None:
        return

    # Align depth to RGB image
    aligned = camera["align_filter"].process(frames)

    if aligned is None:
        return

    aligned = aligned.as_frame_set()

    if aligned is None:
        return

    color_frame = aligned.get_color_frame()
    depth_frame = aligned.get_depth_frame()

    if not color_frame or not depth_frame:
        return

    image = frame_to_bgr(color_frame)

    if image is None:
        return

    camera["last_image"] = image.copy()

    depth_mm = frame_to_depth(depth_frame)

    # Check alignment
    if image.shape[:2] != depth_mm.shape:

        print(
            f"{name} - Alignment mismatch:",
            image.shape[:2],
            depth_mm.shape
        )

        return

    # ========================================================
    # CAMERA CALIBRATION
    # ========================================================

    if camera["K"] is None:

        camera_param = (
            camera["pipeline"].get_camera_param()
        )

        intr = camera_param.rgb_intrinsic

        if (
            intr.width != image.shape[1]
            or intr.height != image.shape[0]
        ):
            raise RuntimeError(
                f"{name}: RGB calibration resolution mismatch"
            )

        camera["K"], camera["D"] = get_intrinsics(
            camera_param
        )

        print(
            f"{name} - Aligned image resolution:",
            image.shape[1],
            image.shape[0]
        )

    # ========================================================
    # FPS ESTIMATION
    # ========================================================

    now = time.monotonic()

    dt = now - camera["last_frame_time"]

    camera["last_frame_time"] = now

    if dt > 0:

        camera["fps"] = (
            0.9 * camera["fps"]
            + 0.1 / dt
        )

    # ========================================================
    # HAND DETECTION
    # ========================================================

    hands = camera["hand_detector"].detect(
        image,
        preferred_center=camera["last_palm"],
    )

    marker, mask, status = detect_marker(
        image,
        hands,
        name,
        camera["last_palm"],
        camera["preferred_side"],
    )

    if marker is not None:
        camera["last_palm"] = np.asarray(
            marker["center"], dtype=np.float32
        )
        camera["missed_hand_frames"] = 0
    else:
        camera["missed_hand_frames"] += 1
        if camera["missed_hand_frames"] >= MAX_MISSED_HAND_FRAMES:
            camera["last_palm"] = None

    valid_tracking = False
    depth = None
    fraction = 0.0
    


    # ========================================================
    # 3D POSITION RECONSTRUCTION
    # ========================================================

    if marker is not None:

        u, v = marker["center"]

        depth, fraction = estimate_depth(
            depth_mm,
            marker["mask"]
        )

        if depth is not None:

            position = pixel_to_3d(
                u,
                v,
                depth,
                camera["K"],
                camera["D"]
            )

            # Independent smoothing for each camera
            camera["smoothed_position"] = smooth_position(
                position,
                camera["smoothed_position"]
            )
            camera["position_missed_frames"] = 0

            if camera["board_to_camera_rvec"] is not None:
                camera["world_position"] = camera_to_board(
                    camera["smoothed_position"], camera
                )
            else:
                camera["world_position"] = None

            valid_tracking = True
            status = "TRACKING"
            camera["last_valid_position_time"] = time.monotonic()

            x, y, z = camera["smoothed_position"]

            if now - camera["last_print"] >= PRINT_INTERVAL:

                print(
                    f"{name} | "
                    f"Palm position: "
                    f"X={x:+.3f} m | "
                    f"Y={y:+.3f} m | "
                    f"Z={z:.3f} m | "
                    f"FPS={camera['fps']:.1f}"
                )

                camera["last_print"] = now

        else:

            status = "INVALID DEPTH"

    # Hold the last stable 3D position through brief detector/depth misses.
    if not valid_tracking:
        if (
            camera["smoothed_position"] is not None
            and camera["position_missed_frames"]
            <= MAX_POSITION_HOLD_FRAMES
        ):
            status = "HOLDING TRACK"
        else:
            camera["smoothed_position"] = None
            camera["world_position"] = None

    camera["display_hands"] = (
        [marker["landmarks"]]
        if marker is not None and marker["landmarks"] is not None
        else []
    )
    camera["display_marker"] = marker
    camera["display_mask"] = mask
    camera["display_status"] = status
    camera["display_valid"] = valid_tracking



# ============================================================
# MAIN LOOP
# ============================================================

def main():

    ctx, cameras = initialize_cameras()
    load_camera_calibration(cameras)

    try:

        initialize_hsv_controls()

        while True:

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            elif key == ord("r"):
                for camera in cameras:
                    camera["smoothed_position"] = None
                    camera["world_position"] = None
                    camera["last_palm"] = None
                    camera["missed_hand_frames"] = 0
                    camera["position_missed_frames"] = 0

            elif key == ord("s"):
                save_hsv_settings()

            calibrate_requested = key == ord("c")

            for camera_index, camera in enumerate(cameras):
                if camera_index > 0:
                    reference_position = cameras[0]["world_position"]
                    if reference_position is None:
                        reference_position = cameras[0]["smoothed_position"]

                    if (
                        reference_position is not None
                        and camera["board_to_camera_rvec"] is not None
                        and camera["K"] is not None
                    ):
                        camera["last_palm"] = project_board_point(
                            cameras[0]["world_position"]
                            if cameras[0]["world_position"] is not None
                            else reference_position,
                            camera,
                        )
                process_camera(camera)

            if calibrate_requested:
                try:
                    calibrate_cameras(cameras)
                except (ValueError, cv2.error) as error:
                    print("Kalibrierung fehlgeschlagen:", error)

            target_camera = cameras[0]
            camera_views = []

            fused_position = fuse_world_positions(
                cameras,
                None,
            )

            for camera in cameras:
                if camera["last_image"] is None:
                    continue

                view = camera["last_image"].copy()
                draw_landmarks(view, camera["display_hands"])
                draw_marker(
                    view,
                    camera["display_marker"],
                    camera["display_valid"],
                )

                if (
                    fused_position is not None
                    and camera["board_to_camera_rvec"] is not None
                    and camera["K"] is not None
                ):
                    pixel = project_board_point(fused_position, camera)
                    cv2.drawMarker(
                        view,
                        pixel,
                        (0, 0, 255),
                        cv2.MARKER_CROSS,
                        30,
                        3,
                    )

                if camera["display_valid"]:
                    camera_status = "TRACKING"
                    camera_status_color = (0, 255, 0)
                else:
                    camera_status = camera["display_status"]
                    camera_status_color = (0, 0, 255)

                cv2.putText(
                    view,
                    camera_status,
                    (20, 68),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    camera_status_color,
                    2,
                    cv2.LINE_AA,
                )

                cv2.putText(
                    view,
                    f"FPS: {camera['fps']:.1f}",
                    (20, view.shape[0] - 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                camera_views.append(view)

            if camera_views:
                common_height = min(view.shape[0] for view in camera_views)
                resized_views = []

                for view in camera_views:
                    scale = common_height / view.shape[0]
                    resized_width = int(view.shape[1] * scale)
                    resized_views.append(
                        cv2.resize(view, (resized_width, common_height))
                    )

                display = cv2.hconcat(resized_views)

                cv2.putText(
                    display,
                    "Two-camera view: common hand tracking",
                    (20, display.shape[0] - 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow(HSV_WINDOW, display)

    except KeyboardInterrupt:
        pass

    finally:
        for camera in cameras:
            camera["hand_detector"].close()
            camera["pipeline"].stop()

        cv2.destroyAllWindows()
        print("Tracking stopped.")


if __name__ == "__main__":
    main()
