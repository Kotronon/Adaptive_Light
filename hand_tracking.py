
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


# ============================================================
# CONFIGURATION
# ============================================================

HSV_FILE = Path(__file__).with_name("hsv_config.json")

HSV_DEFAULT = [95, 80, 50, 135, 255, 255]

MIN_MARKER_AREA = 800
MAX_MARKER_AREA = float("inf")

MIN_DEPTH_MM = 250
MAX_DEPTH_MM = 3000

MIN_VALID_DEPTH_PIXELS = 10

ALPHA = 0.3

PRINT_INTERVAL = 0.2

KERNEL = np.ones((5, 5), np.uint8)

TRACK_WINDOW = "Hand Tracking"
MASK_WINDOW = "HSV Mask"
DEPTH_WINDOW = "Aligned Depth"
HSV_WINDOW = "HSV Settings"







# ============================================================
# CAMERA INITIALIZATION
# ============================================================

def initialize_camera():

    ctx = Context()
    ctx.enable_net_device_enumeration(True)

    devices = ctx.query_devices()

    if devices.get_count() == 0:
        raise RuntimeError("No Orbbec camera found.")

    device = devices.get_device_by_index(0)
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

    return ctx, pipeline, align_filter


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
    cv2.resizeWindow(HSV_WINDOW, 420, 300)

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

def detect_marker(image):

    hsv = cv2.cvtColor(
        image, cv2.COLOR_BGR2HSV
    )

    lower, upper = get_hsv_settings()

    mask = cv2.inRange(hsv, lower, upper)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, KERNEL
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, KERNEL
    )

    contours, _ = cv2.findContours(
        mask,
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
        return None, mask, "NO GLOVE"

    # Select largest blue object
    contour = max(
        valid_contours,
        key=cv2.contourArea
    )

    # Calculate center of glove
    moments = cv2.moments(contour)

    if moments["m00"] == 0:
        return None, mask, "INVALID GLOVE"

    u = int(moments["m10"] / moments["m00"])
    v = int(moments["m01"] / moments["m00"])

    # Create glove mask
    marker_mask = np.zeros_like(mask)

    cv2.drawContours(
        marker_mask, [contour],
        -1, 255, thickness=-1
    )

    marker_mask = cv2.bitwise_and(
        marker_mask, mask
    )

    # Remove boundary pixels
    marker_mask = cv2.erode(
        marker_mask, KERNEL, iterations=1
    )

    # Restrict depth estimation to the center
    center_mask = np.zeros_like(mask)

    cv2.circle(
        center_mask, (u, v), 20, 255, -1
    )

    marker_mask = cv2.bitwise_and(
        marker_mask, center_mask
    )

    result = {
        "center": (u, v),
        "contour": contour,
        "mask": marker_mask,
        "area": cv2.contourArea(contour)
    }

    return result, mask, "GLOVE FOUND"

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


# ============================================================
# VISUALIZATION
# ============================================================

def visualize_depth(depth_mm):

    depth_vis = np.clip(
        (depth_mm - MIN_DEPTH_MM)
        / (MAX_DEPTH_MM - MIN_DEPTH_MM)
        * 255,
        0,
        255
    ).astype(np.uint8)

    depth_vis = cv2.applyColorMap(
        depth_vis, cv2.COLORMAP_JET
    )

    invalid = (
        (depth_mm < MIN_DEPTH_MM)
        | (depth_mm > MAX_DEPTH_MM)
    )

    depth_vis[invalid] = 0

    return depth_vis


def draw_text(image, text, position, color=(255, 255, 255)):

    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        4,
        cv2.LINE_AA
    )

    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        1,
        cv2.LINE_AA
    )


# ============================================================
# MAIN LOOP
# ============================================================

def main():

    ctx, pipeline, align_filter = initialize_camera()

    smoothed_position = None
    K = None
    D = None

    last_print = 0.0
    last_frame_time = time.monotonic()

    fps = 0.0

    try:

        initialize_hsv_controls()

        for window in [
            TRACK_WINDOW,
            MASK_WINDOW,
            DEPTH_WINDOW
        ]:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 640, 480)

        print("Q / ESC: quit")
        print("R: reset smoothing")
        print("S: save HSV settings")


        while True:

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            elif key == ord("r"):
                smoothed_position = None

            elif key == ord("s"):
                save_hsv_settings()

            frames = pipeline.wait_for_frames(100)

            if frames is None:
                smoothed_position = None
                continue

            # Align depth to RGB image
            aligned = align_filter.process(frames)

            if aligned is None:
                smoothed_position = None
                continue

            aligned = aligned.as_frame_set()

            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()

            if not color_frame or not depth_frame:
                smoothed_position = None
                continue

            image = frame_to_bgr(color_frame)

            if image is None:
                continue

            depth_mm = frame_to_depth(depth_frame)

            # RGB and depth must have identical dimensions
            if image.shape[:2] != depth_mm.shape:

                print(
                    "Alignment mismatch:",
                    image.shape[:2],
                    depth_mm.shape
                )

                smoothed_position = None
                continue

            # Read camera calibration
            if K is None:

                camera_param = pipeline.get_camera_param()

                intr = camera_param.rgb_intrinsic

                if (
                    intr.width != image.shape[1]
                    or intr.height != image.shape[0]
                ):
                    raise RuntimeError(
                        "RGB calibration resolution mismatch"
                    )

                K, D = get_intrinsics(camera_param)

                print(
                    "Aligned image resolution:",
                    image.shape[1],
                    image.shape[0]
                )

            # FPS estimation
            now = time.monotonic()

            dt = now - last_frame_time
            last_frame_time = now

            if dt > 0:
                fps = 0.9 * fps + 0.1 / dt

            # Detect colored marker
            marker, mask, status = detect_marker(image)

            depth_vis = visualize_depth(depth_mm)
            

            valid_tracking = False

            if marker is not None:

                u, v = marker["center"]

                depth, fraction = estimate_depth(
                    depth_mm,
                    marker["mask"]
                )

                cv2.drawContours(
                    image,
                    [marker["contour"]],
                    -1,
                    (0, 255, 255),
                    2
                )

                cv2.circle(
                    image,
                    (u, v),
                    6,
                    (0, 255, 255),
                    -1
                )

                if depth is not None:

                    position = pixel_to_3d(
                        u, v, depth, K, D
                    )

                    smoothed_position = smooth_position(
                        position,
                        smoothed_position
                    )

                    x, y, z = smoothed_position

                    valid_tracking = True
                    status = "TRACKING"

                    cv2.circle(
                        image,
                        (u, v),
                        14,
                        (0, 255, 0),
                        2
                    )

                    cv2.circle(
                        depth_vis,
                        (u, v),
                        14,
                        (255, 255, 255),
                        2
                    )

                    draw_text(
                        image,
                        f"X: {x:.3f} m",
                        (20, 65)
                    )

                    draw_text(
                        image,
                        f"Y: {y:.3f} m",
                        (20, 95)
                    )

                    draw_text(
                        image,
                        f"Z: {z:.3f} m",
                        (20, 125)
                    )

                    draw_text(
                        image,
                        f"Depth: {depth:.0f} mm",
                        (20, 155)
                    )

                    draw_text(
                        image,
                        f"Valid depth: {fraction:.0%}",
                        (20, 185)
                    )

                    if now - last_print >= PRINT_INTERVAL:

                        print(
                            f"Hand position: "
                            f"X={x:+.3f} m | "
                            f"Y={y:+.3f} m | "
                            f"Z={z:.3f} m | "
                            f"FPS={fps:.1f}"
                        )

                        last_print = now

                else:
                    status = "INVALID DEPTH"

            if not valid_tracking:
                smoothed_position = None

            status_color = (
                (0, 255, 0)
                if valid_tracking
                else (0, 0, 255)
            )

            draw_text(
                image,
                status,
                (20, 30),
                status_color
            )

            draw_text(
                image,
                f"FPS: {fps:.1f}",
                (20, image.shape[0] - 20)
            )

            cv2.imshow(TRACK_WINDOW, image)
            cv2.imshow(MASK_WINDOW, mask)
            cv2.imshow(DEPTH_WINDOW, depth_vis)

            # Keep HSV control window visible
            settings_image = np.zeros(
                (40, 400, 3),
                dtype=np.uint8
            )

            cv2.imshow(
                HSV_WINDOW,
                settings_image
            )

    except KeyboardInterrupt:
        pass

    finally:

        pipeline.stop()
        cv2.destroyAllWindows()

        print("Tracking stopped.")


if __name__ == "__main__":
    main()
