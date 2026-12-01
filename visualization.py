
import cv2
import numpy as np


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


TRACK_WINDOW = "World Hand Tracking"
MASK_WINDOW = "HSV Mask"
DEPTH_WINDOW = "Aligned Depth"
HSV_WINDOW = TRACK_WINDOW

def initialize_windows(camera_name="Camera 1"):

    for window in [
        TRACK_WINDOW,
        MASK_WINDOW,
        DEPTH_WINDOW
    ]:
        name = f"{camera_name} - {window}"

        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name, 640, 480)


def draw_text(image, text, position,
              color=(255, 255, 255)):

    cv2.putText(
        image, text, position,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (0, 0, 0), 4, cv2.LINE_AA
    )

    cv2.putText(
        image, text, position,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, color, 1, cv2.LINE_AA
    )


def draw_landmarks(image, hands,
                   show_numbers=False):

    for points in hands:

        # Draw hand skeleton
        for start, end in HAND_CONNECTIONS:

            cv2.line(
                image,
                tuple(map(int, points[start])),
                tuple(map(int, points[end])),
                (0, 255, 0),
                2
            )

        # Draw individual landmarks
        for i, (u, v) in enumerate(points):

            u, v = int(u), int(v)

            cv2.circle(
                image,
                (u, v),
                4,
                (255, 0, 255),
                -1
            )

            if show_numbers:

                draw_text(
                    image,
                    str(i),
                    (u + 5, v - 5)
                )

    return image


def visualize_depth(depth_mm,
                    min_depth_mm,
                    max_depth_mm):

    depth_vis = np.clip(
        (depth_mm - min_depth_mm)
        / (max_depth_mm - min_depth_mm)
        * 255,
        0,
        255
    ).astype(np.uint8)

    depth_vis = cv2.applyColorMap(
        depth_vis, cv2.COLORMAP_JET
    )

    invalid = (
        (depth_mm < min_depth_mm)
        | (depth_mm > max_depth_mm)
        | ~np.isfinite(depth_mm)
    )

    depth_vis[invalid] = 0

    return depth_vis


def draw_marker(image, marker, valid_tracking):

    if marker is None:
        return image

    u, v = marker["center"]

    # Glove contour
    cv2.drawContours(
        image,
        [marker["contour"]],
        -1,
        (0, 255, 255),
        2
    )

    # Anatomical palm center
    cv2.circle(
        image,
        (u, v),
        6,
        (0, 0, 255),
        -1
    )

    if valid_tracking:

        cv2.circle(
            image,
            (u, v),
            14,
            (0, 255, 0),
            2
        )

    return image


def draw_tracking_info(
    image,
    position,
    depth,
    fraction,
    status,
    fps,
    valid_tracking
):

    status_color = (
        (0, 255, 0)
        if valid_tracking
        else (0, 0, 255)
    )

    draw_text(
        image, status,
        (20, 30), status_color
    )

    draw_text(
        image,
        f"FPS: {fps:.1f}",
        (20, image.shape[0] - 20)
    )

    if position is not None and valid_tracking:

        x, y, z = position

        lines = [
            f"X: {x:.3f} m",
            f"Y: {y:.3f} m",
            f"Z: {z:.3f} m",
            f"Depth: {depth:.0f} mm",
            f"Valid depth: {fraction:.0%}"
        ]

        for i, text in enumerate(lines):

            draw_text(
                image,
                text,
                (20, 65 + i * 30)
            )

    return image


def show_tracking(
    image,
    depth_mm,
    mask,
    hands,
    marker,
    position,
    depth,
    fraction,
    status,
    fps,
    valid_tracking,
    min_depth_mm,
    max_depth_mm,
    show_numbers=False,
    camera_name="Camera 1"
):

    # Never modify original camera image
    display_image = image.copy()

    # Create depth visualization
    depth_vis = visualize_depth(
        depth_mm,
        min_depth_mm,
        max_depth_mm
    )

    # Draw landmarks on RGB image
    draw_landmarks(
        display_image,
        hands,
        show_numbers
    )

    # Draw landmarks on depth image
    draw_landmarks(
        depth_vis,
        hands,
        show_numbers
    )

    # Draw glove contour and palm center
    draw_marker(
        display_image,
        marker,
        valid_tracking
    )

    if marker is not None and valid_tracking:

        cv2.circle(
            depth_vis,
            marker["center"],
            14,
            (255, 255, 255),
            2
        )

    # Display tracking information
    draw_tracking_info(
        display_image,
        position,
        depth,
        fraction,
        status,
        fps,
        valid_tracking
    )

    # Camera-specific windows
    cv2.imshow(
        f"{camera_name} - {TRACK_WINDOW}",
        display_image
    )

    cv2.imshow(
        f"{camera_name} - {MASK_WINDOW}",
        mask
    )

    cv2.imshow(
        f"{camera_name} - {DEPTH_WINDOW}",
        depth_vis
    )

    # Shared HSV control window
    settings_image = np.zeros(
        (40, 400, 3),
        dtype=np.uint8
    )

    cv2.imshow(HSV_WINDOW, settings_image)

