
import cv2
import numpy as np
import math
import time
import serial

from pyorbbecsdk import (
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

# Serial communication
# False: Tracking without connected motors
ENABLE_MOTORS = False
SERIAL_PORT = "/dev/cu.usbserial-0001"
BAUD_RATE = 115200

# Example geometry in meters.
# Replace with measured/calibrated values.
CAMERA_HEIGHT = 0.90

# Camera mounted vertically above the table:
# Camera X -> table X
# Camera Y -> negative table Y
# Camera Z -> negative table Z
R_CAMERA_TO_WORLD = np.diag([1.0, -1.0, -1.0])

T_CAMERA_TO_WORLD = np.array([
    0.0, 0.0, CAMERA_HEIGHT
])

# Table surface: Z = 0
TABLE_HEIGHT = 0.0

# Allowed target area in table coordinates
WORKSPACE_X = (-0.30, 0.30)
WORKSPACE_Y = (-0.20, 0.20)

# Spot positions: X, Y, Z in meters
SPOT_POSITIONS = [
    np.array([-0.45, 0.0, 0.75]),
    np.array([+0.45, 0.0, 0.75]),
]

# Magenta marker in HSV color space
HSV_LOWER = np.array([140, 80, 80])
HSV_UPPER = np.array([179, 255, 255])

MIN_MARKER_AREA = 80
MIN_DEPTH = 0.20
MAX_DEPTH = 2.00

# Smoothing: 0 = strong smoothing, 1 = no smoothing
ALPHA = 0.35

# Motor update frequency
CONTROL_HZ = 20

# Mechanical calibration
PAN_OFFSET = [90.0, 90.0]
TILT_OFFSET = [90.0, 90.0]

PAN_SIGN = [1.0, 1.0]
TILT_SIGN = [1.0, 1.0]

SERVO_MIN = 10.0
SERVO_MAX = 170.0

# Nominal pan reference directions
PAN_REFERENCE = [90.0, -90.0]


# ============================================================
# CAMERA INITIALIZATION
# ============================================================

def initialize_camera():

    pipeline = Pipeline()
    config = Config()

    color_profiles = pipeline.get_stream_profile_list(
        OBSensorType.COLOR_SENSOR
    )

    depth_profiles = pipeline.get_stream_profile_list(
        OBSensorType.DEPTH_SENSOR
    )

    color_profile = (
        color_profiles.get_default_video_stream_profile()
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

    print("Camera initialized")

    return pipeline, align_filter


# ============================================================
# COLOR FRAME CONVERSION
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
        return cv2.cvtColor(image, cv2.COLOR_YUV2BGR_YUY2)

    if fmt == OBFormat.UYVY:
        image = data.reshape(height, width, 2)
        return cv2.cvtColor(image, cv2.COLOR_YUV2BGR_UYVY)

    raise RuntimeError(f"Unsupported color format: {fmt}")


# ============================================================
# MARKER DETECTION
# ============================================================

def detect_marker(image):

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(
        hsv, HSV_LOWER, HSV_UPPER
    )

    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    valid = [
        c for c in contours
        if cv2.contourArea(c) >= MIN_MARKER_AREA
    ]

    # Reject ambiguous detections instead of following
    # a potentially incorrect hand.
    if len(valid) != 1:
        return None, mask, None

    contour = valid[0]
    moments = cv2.moments(contour)

    if moments["m00"] == 0:
        return None, mask, None

    u = int(moments["m10"] / moments["m00"])
    v = int(moments["m01"] / moments["m00"])

    marker_mask = np.zeros_like(mask)

    cv2.drawContours(
        marker_mask, [contour], -1, 255, -1
    )

    marker_mask = cv2.bitwise_and(marker_mask, mask)

    return (u, v), mask, marker_mask


# ============================================================
# DEPTH ESTIMATION
# ============================================================

def estimate_depth(depth_image, marker_mask):

    # Only use depth values inside the marker.
    values = depth_image[marker_mask > 0]

    values = values[
        (values > MIN_DEPTH) &
        (values < MAX_DEPTH)
    ]

    if len(values) < 10:
        return None

    # Median is more robust against outliers.
    return float(np.median(values))


# ============================================================
# 3D RECONSTRUCTION
# ============================================================

def pixel_to_3d(u, v, depth, camera_param):

    intr = camera_param.rgb_intrinsic
    dist = camera_param.rgb_distortion

    K = np.array([
        [intr.fx, 0, intr.cx],
        [0, intr.fy, intr.cy],
        [0, 0, 1]
    ], dtype=np.float64)

    D = np.array([
        dist.k1, dist.k2,
        dist.p1, dist.p2,
        dist.k3, dist.k4,
        dist.k5, dist.k6
    ], dtype=np.float64)

    pixel = np.array(
        [[[u, v]]], dtype=np.float64
    )

    normalized = cv2.undistortPoints(
        pixel, K, D
    )[0, 0]

    return np.array([
        normalized[0] * depth,
        normalized[1] * depth,
        depth
    ])


# ============================================================
# COORDINATE TRANSFORMATION
# ============================================================

def camera_to_world(point):

    return (
        R_CAMERA_TO_WORLD @ point
        + T_CAMERA_TO_WORLD
    )


def project_to_table(hand_position):

    return np.array([
        hand_position[0],
        hand_position[1],
        TABLE_HEIGHT
    ])


def inside_workspace(point):

    return (
        WORKSPACE_X[0] <= point[0] <= WORKSPACE_X[1]
        and
        WORKSPACE_Y[0] <= point[1] <= WORKSPACE_Y[1]
    )


# ============================================================
# TARGET SMOOTHING
# ============================================================

def smooth_position(current, previous):

    if previous is None:
        return current

    return (
        ALPHA * current
        + (1.0 - ALPHA) * previous
    )


# ============================================================
# PAN-TILT CALCULATION
# ============================================================

def wrap_angle(angle):

    return (angle + 180.0) % 360.0 - 180.0


def calculate_angles(target, spot_index):

    spot = SPOT_POSITIONS[spot_index]

    dx, dy, dz = target - spot

    horizontal_distance = math.hypot(dx, dy)

    # Reference orientation:
    # Pan = 0 along positive world Y.
    pan = math.degrees(math.atan2(dx, dy))

    # Tilt = 0 when pointing vertically down.
    tilt = math.degrees(
        math.atan2(horizontal_distance, -dz)
    )

    pan_relative = wrap_angle(
        pan - PAN_REFERENCE[spot_index]
    )

    pan_servo = (
        PAN_OFFSET[spot_index]
        + PAN_SIGN[spot_index] * pan_relative
    )

    tilt_servo = (
        TILT_OFFSET[spot_index]
        + TILT_SIGN[spot_index] * tilt
    )

    # Reject unreachable targets instead of forcing
    # a servo against its mechanical limits.
    if not (
        SERVO_MIN <= pan_servo <= SERVO_MAX
        and
        SERVO_MIN <= tilt_servo <= SERVO_MAX
    ):
        return None

    return int(round(pan_servo)), int(round(tilt_servo))


# ============================================================
# SERIAL COMMUNICATION
# ============================================================

def initialize_serial():

    if not ENABLE_MOTORS:
        print("Dry-run mode: Motors disabled")
        return None

    connection = serial.Serial(
        SERIAL_PORT,
        BAUD_RATE,
        timeout=0.1,
        write_timeout=0.1
    )

    time.sleep(2)

    connection.write(b"STOP\n")

    return connection


def send_angles(connection, angles):

    command = (
        f"TRACK,"
        f"{angles[0][0]},{angles[0][1]},"
        f"{angles[1][0]},{angles[1][1]}\n"
    )

    if connection is not None:
        connection.write(command.encode("ascii"))


def send_stop(connection):

    if connection is not None:
        connection.write(b"STOP\n")


# ============================================================
# MAIN LOOP
# ============================================================

def main():

    pipeline, align_filter = initialize_camera()

    connection = None
    smoothed_target = None
    last_update = 0.0
    camera_param = None

    try:

        connection = initialize_serial()

        while True:

            frames = pipeline.wait_for_frames(100)

            if frames is None:
                send_stop(connection)
                smoothed_target = None

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                continue

            aligned = align_filter.process(frames)

            if aligned is None:
                send_stop(connection)
                smoothed_target = None
                continue

            aligned = aligned.as_frame_set()

            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()

            if not color_frame or not depth_frame:
                send_stop(connection)
                smoothed_target = None
                continue

            if camera_param is None:
                camera_param = pipeline.get_camera_param()

            image = frame_to_bgr(color_frame)

            if image is None:
                send_stop(connection)
                smoothed_target = None
                continue

            depth_image = np.frombuffer(
                depth_frame.get_data(),
                dtype=np.uint16
            ).reshape(
                depth_frame.get_height(),
                depth_frame.get_width()
            )

            # Orbbec depth scale converts raw values to mm.
            # Divide by 1000 to obtain meters.
            depth_image = (
                depth_image.astype(np.float32)
                * depth_frame.get_depth_scale()
                / 1000.0
            )

            if depth_image.shape != image.shape[:2]:
                send_stop(connection)
                smoothed_target = None
                continue

            marker, mask, marker_mask = detect_marker(image)

            status = "TRACKING LOST"
            valid_tracking = False

            if marker is not None:

                u, v = marker

                depth = estimate_depth(
                    depth_image, marker_mask
                )

                if depth is not None:

                    hand_camera = pixel_to_3d(
                        u, v, depth, camera_param
                    )

                    hand_world = camera_to_world(
                        hand_camera
                    )

                    target = project_to_table(
                        hand_world
                    )

                    if inside_workspace(target):

                        smoothed_target = smooth_position(
                            target, smoothed_target
                        )

                        angles = [
                            calculate_angles(
                                smoothed_target, i
                            )
                            for i in range(
                                len(SPOT_POSITIONS)
                            )
                        ]

                        if all(a is not None for a in angles):

                            valid_tracking = True
                            status = "TRACKING"

                            now = time.monotonic()

                            if now - last_update >= 1 / CONTROL_HZ:

                                send_angles(
                                    connection, angles
                                )

                                print(
                                    f"Hand: {hand_world.round(3)} | "
                                    f"Target: {smoothed_target.round(3)} | "
                                    f"Spot 1: {angles[0]} | "
                                    f"Spot 2: {angles[1]}"
                                )

                                last_update = now

                            cv2.circle(
                                image, (u, v), 12,
                                (0, 255, 0), 2
                            )

                            cv2.putText(
                                image,
                                f"Depth: {depth:.2f} m",
                                (u + 15, v),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, (0, 255, 0), 2
                            )

                            cv2.putText(
                                image,
                                f"Spot 1: {angles[0]}",
                                (20, 65),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (255, 255, 255), 2
                            )

                            cv2.putText(
                                image,
                                f"Spot 2: {angles[1]}",
                                (20, 95),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (255, 255, 255), 2
                            )

                        else:
                            status = "MOTOR LIMIT"

                    else:
                        status = "OUTSIDE WORKSPACE"

            if not valid_tracking:

                send_stop(connection)
                smoothed_target = None

            status_color = (
                (0, 255, 0) if valid_tracking
                else (0, 0, 255)
            )

            cv2.putText(
                image, status, (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, status_color, 2
            )

            cv2.imshow("Adaptive Lighting", image)
            cv2.imshow("Marker Mask", mask)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

    except KeyboardInterrupt:
        pass

    finally:

        try:
            send_stop(connection)
        finally:

            if connection is not None:
                connection.close()

            pipeline.stop()
            cv2.destroyAllWindows()

        print("System stopped")


if __name__ == "__main__":
    main()
