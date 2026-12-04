
"""
Capture pointing-axis reference measurements.

Controls:
    SPACE   Freeze camera images
    Click   Select P1 and P2
    C       Save measurement
    R       Reset / return to live view
    Q       Quit

No Arduino commands are sent.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from pyorbbecsdk import (
    AlignFilter,
    OBStreamType,
    OBFormat
)

import hand_tracking as tracking


ROOT = Path(__file__).resolve().parent

EXTRINSICS_FILE = ROOT / "camera_extrinsics.json"
OUTPUT_FILE = ROOT / "pointing_measurements.json"

MARKER_ID = 22
MARKER_LENGTH_M = 0.060

# Must match the dictionary used in arm_marker_calibration.py.
ARUCO_DICTIONARY = cv2.aruco.DICT_4X4_50

MIN_POINT_DISTANCE_M = 0.10

MIN_DEPTH_M = 0.15
MAX_DEPTH_M = 3.0

DEPTH_PATCH_RADIUS = 2
MAX_DEPTH_SPREAD_MM = 15.0

MAX_MARKER_REPROJECTION_PX = 2.0

CAPTURE_FRAMES = 15
MIN_MARKER_FRAMES = 10

MAX_MARKER_STD_MM = 15.0
MAX_ROTATION_SPREAD_DEG = 5.0

HOME = [90, 90, 90, 90, 90, 73]


def normalize(vector):

    vector = np.asarray(vector, dtype=float)

    norm = np.linalg.norm(vector)

    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("Invalid vector")

    return vector / norm


def average_rotation(rotations):

    u, _, vt = np.linalg.svd(
        np.mean(rotations, axis=0)
    )

    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(u @ vt)

    return u @ correction @ vt


def rotation_error_deg(a, b):

    relative = a.T @ b

    cosine = (
        np.trace(relative) - 1.0
    ) / 2.0

    return float(
        np.degrees(
            np.arccos(
                np.clip(cosine, -1.0, 1.0)
            )
        )
    )


def load_extrinsics():

    data = json.loads(
        EXTRINSICS_FILE.read_text()
    )

    return data["cameras"]


def get_camera_transform(name, extrinsics):

    if name not in extrinsics:
        raise RuntimeError(
            f"No calibration for {name}"
        )

    entry = extrinsics[name]

    rotation = entry.get(
        "rotation",
        entry.get("rvec")
    )

    translation = entry.get(
        "translation",
        entry.get("tvec")
    )

    if rotation is None or translation is None:
        raise RuntimeError(
            f"Unknown extrinsics format for {name}: "
            f"{list(entry.keys())}"
        )

    rotation = np.asarray(
        rotation, dtype=float
    )

    translation = np.asarray(
        translation, dtype=float
    ).reshape(3)

    if rotation.size == 3:

        rotation, _ = cv2.Rodrigues(
            rotation.reshape(3, 1)
        )

    elif rotation.shape != (3, 3):

        raise ValueError(
            "Invalid extrinsic rotation"
        )

    if (
        not np.all(np.isfinite(rotation))
        or not np.all(np.isfinite(translation))
        or not np.allclose(
            rotation.T @ rotation,
            np.eye(3),
            atol=1e-4
        )
        or not np.isclose(
            np.linalg.det(rotation), 1.0,
            atol=1e-4
        )
    ):
        raise ValueError(
            "Invalid camera transformation"
        )

    return rotation, translation


def camera_to_board(point, camera):

    return (
        camera["R"].T
        @ (
            np.asarray(point)
            - camera["t"]
        )
    )


def get_intrinsics(pipeline):

    params = pipeline.get_camera_param()

    intr = params.rgb_intrinsic
    dist = params.rgb_distortion

    K = np.array([
        [intr.fx, 0, intr.cx],
        [0, intr.fy, intr.cy],
        [0, 0, 1]
    ], dtype=float)

    D = np.array([
        dist.k1,
        dist.k2,
        dist.p1,
        dist.p2,
        dist.k3,
        getattr(dist, "k4", 0.0),
        getattr(dist, "k5", 0.0),
        getattr(dist, "k6", 0.0)
    ], dtype=float)

    return K, D, (
        int(intr.width),
        int(intr.height)
    )


def color_to_bgr(frame):

    width = frame.get_width()
    height = frame.get_height()

    raw = np.frombuffer(
        frame.get_data(),
        dtype=np.uint8
    )

    fmt = frame.get_format()

    if fmt == OBFormat.RGB:

        image = raw.reshape(
            height, width, 3
        )

        return cv2.cvtColor(
            image,
            cv2.COLOR_RGB2BGR
        )

    if fmt == OBFormat.BGR:

        return raw.reshape(
            height, width, 3
        ).copy()

    if fmt == OBFormat.MJPG:

        return cv2.imdecode(
            raw,
            cv2.IMREAD_COLOR
        )

    raise RuntimeError(
        f"Unsupported color format: {fmt}"
    )


def initialize_cameras():

    extrinsics = load_extrinsics()

    context, cameras = (
        tracking.initialize_cameras()
    )

    prepared = []

    for camera in cameras:

        name = camera["name"]

        pipeline = camera["pipeline"]

        R, t = get_camera_transform(
            name, extrinsics
        )

        prepared.append({
            "name": name,

            "pipeline": pipeline,

            "align": AlignFilter(
                align_to_stream=(
                    OBStreamType.COLOR_STREAM
                )
            ),

            "R": R,
            "t": t,

            "K": None,
            "D": None,
            "resolution": None,

            # IPPE can return two plausible poses for a flat marker.
            # Keep the prior solution so the selected pose stays on
            # the same branch while the marker remains in view.
            "last_marker_rotation_camera": None,
            "last_marker_time": None,

            "latest": None
        })

        print("Prepared:", name)

    return context, prepared


def create_detector():

    dictionary = (
        cv2.aruco.getPredefinedDictionary(
            ARUCO_DICTIONARY
        )
    )

    parameters = (
        cv2.aruco.DetectorParameters()
    )

    parameters.cornerRefinementMethod = (
        cv2.aruco.CORNER_REFINE_SUBPIX
    )

    return cv2.aruco.ArucoDetector(
        dictionary,
        parameters
    )


def detect_marker(image, camera, detector):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    corners, ids, _ = (
        detector.detectMarkers(gray)
    )

    if ids is None:
        return None

    half = MARKER_LENGTH_M / 2.0

    object_points = np.array([
        [-half, half, 0],
        [half, half, 0],
        [half, -half, 0],
        [-half, -half, 0]
    ], dtype=np.float64)

    for marker_corners, marker_id in zip(
        corners,
        ids.flatten()
    ):

        if int(marker_id) != MARKER_ID:
            continue

        pixels = marker_corners.reshape(
            4, 2
        ).astype(np.float64)

        ok, rvecs, tvecs, errors = cv2.solvePnPGeneric(
            object_points,
            pixels,
            camera["K"],
            camera["D"],
            flags=cv2.SOLVEPNP_IPPE_SQUARE
        )

        if not ok:
            continue

        # A square marker is planar, so IPPE returns two pose candidates.
        # Near a grazing view their reprojection errors can be almost equal;
        # choosing argmin(errors) independently each frame makes the marker
        # normal (the blue axis) jump between the two solutions.
        candidates = []
        for rvec, tvec in zip(rvecs, tvecs):
            tvec = tvec.reshape(3)
            if tvec[2] <= 0:
                continue

            projected, _ = cv2.projectPoints(
                object_points,
                rvec,
                tvec,
                camera["K"],
                camera["D"]
            )
            reprojection = float(np.sqrt(np.mean(np.sum(
                (projected.reshape(4, 2) - pixels) ** 2,
                axis=1
            ))))
            if reprojection <= MAX_MARKER_REPROJECTION_PX:
                R_camera_marker, _ = cv2.Rodrigues(rvec)
                candidates.append((
                    reprojection, rvec, tvec,
                    R_camera_marker
                ))

        if not candidates:
            continue

        candidates.sort(key=lambda item: item[0])
        best_reprojection = candidates[0][0]
        plausible = [
            candidate for candidate in candidates
            if candidate[0] <= best_reprojection + 0.5
        ]

        previous_rotation = camera.get(
            "last_marker_rotation_camera"
        )
        previous_time = camera.get("last_marker_time")
        now = time.monotonic()
        if (
            previous_rotation is not None
            and previous_time is not None
            and now - previous_time <= 1.0
        ):
            selected = min(
                plausible,
                key=lambda candidate: rotation_error_deg(
                    previous_rotation, candidate[3]
                )
            )
        else:
            selected = candidates[0]

        reprojection, rvec, tvec, R_camera_marker = selected
        camera["last_marker_rotation_camera"] = R_camera_marker
        camera["last_marker_time"] = now

        position_board = camera_to_board(
            tvec, camera
        )

        rotation_board = (
            camera["R"].T
            @ R_camera_marker
        )

        return {
            "position": position_board,
            "rotation": rotation_board,
            "corners": pixels,
            "rvec": rvec,
            "tvec": tvec,
            "reprojection_px": reprojection,
            "camera": camera["name"]
        }

    return None


def read_frame(camera, detector):

    frames = camera["pipeline"].wait_for_frames(
        100
    )

    if frames is None:
        return None

    aligned = camera["align"].process(
        frames
    )

    if aligned is None:
        return None

    if hasattr(aligned, "as_frame_set"):
        aligned = aligned.as_frame_set()

    color = aligned.get_color_frame()
    depth = aligned.get_depth_frame()

    if color is None or depth is None:
        return None

    image = color_to_bgr(color)

    if image is None:
        return None

    if camera["K"] is None:

        K, D, resolution = get_intrinsics(
            camera["pipeline"]
        )

        camera["K"] = K
        camera["D"] = D
        camera["resolution"] = resolution

    depth_m = np.frombuffer(
        depth.get_data(),
        dtype=np.uint16
    ).reshape(
        depth.get_height(),
        depth.get_width()
    ).astype(np.float64)

    # Raw depth -> mm -> meters.
    depth_m *= (
        depth.get_depth_scale() / 1000.0
    )

    if image.shape[:2] != depth_m.shape:

        raise RuntimeError(
            f"{camera['name']}: RGB and depth "
            "resolutions do not match"
        )

    if (
        image.shape[1],
        image.shape[0]
    ) != camera["resolution"]:

        raise RuntimeError(
            "Image resolution does not match "
            "color intrinsics"
        )

    marker = detect_marker(
        image, camera, detector
    )

    return {
        "image": image.copy(),
        "depth_m": depth_m.copy(),
        "marker": marker,
        "timestamp": time.monotonic()
    }


def pixel_to_board(x, y, snapshot, camera):

    depth = snapshot["depth_m"]

    height, width = depth.shape

    if not (
        0 <= x < width
        and 0 <= y < height
    ):
        raise ValueError("Pixel outside image")

    r = DEPTH_PATCH_RADIUS

    patch = depth[
        max(0, y-r):min(height, y+r+1),
        max(0, x-r):min(width, x+r+1)
    ]

    valid = patch[
        np.isfinite(patch)
        & (patch >= MIN_DEPTH_M)
        & (patch <= MAX_DEPTH_M)
    ]

    if valid.size < 5:

        raise ValueError(
            "Not enough valid depth pixels"
        )

    z = float(np.median(valid))

    spread_mm = float(
        (
            np.percentile(valid, 90)
            - np.percentile(valid, 10)
        ) * 1000
    )

    if spread_mm > MAX_DEPTH_SPREAD_MM:

        raise ValueError(
            f"Unstable depth: {spread_mm:.1f} mm"
        )

    if (
        not np.isfinite(depth[y, x])
        or depth[y, x] < MIN_DEPTH_M
        or depth[y, x] > MAX_DEPTH_M
        or abs(depth[y, x] - z) > 0.010
    ):
        raise ValueError(
            "Invalid center depth; "
            "click away from object edges"
        )

    pixel = np.array(
        [[[x, y]]],
        dtype=np.float64
    )

    normalized_pixel = cv2.undistortPoints(
        pixel,
        camera["K"],
        camera["D"]
    ).reshape(2)

    point_camera = np.array([
        normalized_pixel[0] * z,
        normalized_pixel[1] * z,
        z
    ])

    point_board = camera_to_board(
        point_camera,
        camera
    )

    return {
        "camera": camera["name"],
        "pixel": [x, y],
        "position_m": point_board.tolist(),
        "depth_m": z,
        "depth_spread_mm": spread_mm
    }


def capture_stationary_pose(
    cameras,
    detector
):

    observations = {
        c["name"]: []
        for c in cameras
    }

    snapshots = {}

    print("\nCapturing stationary marker pose...")

    for _ in range(CAPTURE_FRAMES):

        for camera in cameras:

            frame = read_frame(
                camera, detector
            )

            if frame is None:
                continue

            name = camera["name"]

            snapshots[name] = frame

            if frame["marker"] is not None:

                observations[name].append(
                    frame["marker"]
                )

    candidates = []

    for name, poses in observations.items():

        if len(poses) < MIN_MARKER_FRAMES:
            continue

        positions = np.asarray([
            p["position"] for p in poses
        ])

        rotations = np.asarray([
            p["rotation"] for p in poses
        ])

        position = positions.mean(axis=0)

        std = positions.std(axis=0)

        std_mm = (
            np.linalg.norm(std) * 1000
        )

        rotation = average_rotation(
            rotations
        )

        angular_spread = max(
            rotation_error_deg(rotation, R)
            for R in rotations
        )

        print(
            name,
            "| Frames:", len(poses),
            "| Position std [mm]:",
            round(std_mm, 2),
            "| Rotation spread [deg]:",
            round(angular_spread, 2)
        )

        if std_mm > MAX_MARKER_STD_MM:
            continue

        if (
            angular_spread
            > MAX_ROTATION_SPREAD_DEG
        ):
            continue

        candidates.append({
            "position_m": position.tolist(),

            "rotation": rotation.tolist(),

            "std_m": std.tolist(),

            "num_measurements": len(poses),

            "rotation_spread_deg":
                float(angular_spread),

            "camera": name,

            "reprojection_px": float(
                np.mean([
                    p["reprojection_px"]
                    for p in poses
                ])
            )
        })

    if not candidates:

        raise RuntimeError(
            "No stable Marker 22 measurement"
        )

    # Check agreement when both cameras
    # produce reliable marker measurements.
    if len(candidates) >= 2:

        for i, a in enumerate(candidates):

            for b in candidates[i+1:]:

                position_gap_mm = (
                    np.linalg.norm(
                        np.asarray(a["position_m"])
                        - np.asarray(b["position_m"])
                    ) * 1000
                )

                rotation_gap_deg = (
                    rotation_error_deg(
                        np.asarray(a["rotation"]),
                        np.asarray(b["rotation"])
                    )
                )

                print(
                    "Camera agreement:",
                    round(position_gap_mm, 2), "mm",
                    round(rotation_gap_deg, 2), "deg"
                )

                if (
                    position_gap_mm > 20.0
                    or rotation_gap_deg > 10.0
                ):
                    raise RuntimeError(
                        "Camera marker poses disagree"
                    )

    # Use the most stable measured marker pose.
    best = min(
        candidates,
        key=lambda p: (
            p["rotation_spread_deg"],
            np.linalg.norm(p["std_m"])
        )
    )

    return snapshots, best


def read_servo_angles():

    answer = input(
        "\nCurrent commanded servo angles "
        "(six integers separated by spaces): "
    ).strip()

    if not answer:

        raise ValueError(
            "Enter the actual commanded angles"
        )

    angles = [
        int(x)
        for x in answer.replace(",", " ").split()
    ]

    if len(angles) != 6:

        raise ValueError(
            "Six servo angles required"
        )

    if any(a < 0 or a > 180 for a in angles):

        raise ValueError(
            "Invalid servo angles"
        )

    if angles[5] != 73:

        raise ValueError(
            "Keep gripper fixed at 73 degrees"
        )

    return angles


def save_samples(samples):

    data = {
        "coordinate_frame": "charuco_board",

        "marker_length_m": MARKER_LENGTH_M,

        "marker_roles": {
            "22": "gripper_light"
        },

        "camera_extrinsics_sha256":
            hashlib.sha256(
                EXTRINSICS_FILE.read_bytes()
            ).hexdigest(),

        "samples": samples
    }

    temporary = OUTPUT_FILE.with_suffix(
        ".tmp"
    )

    temporary.write_text(
        json.dumps(data, indent=2)
    )

    temporary.replace(OUTPUT_FILE)

    print("\nSaved:", OUTPUT_FILE)


def main():
    global OUTPUT_FILE

    parser = argparse.ArgumentParser(
        description="Capture the mounted spot's pointing axis relative to marker 22."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_FILE,
        help="Output JSON path (default: pointing_measurements.json)",
    )
    args = parser.parse_args()

    OUTPUT_FILE = args.output.resolve()

    if OUTPUT_FILE.exists():

        raise FileExistsError(
            f"{OUTPUT_FILE.name} already exists. "
            "Rename it before starting a new session."
        )

    context, cameras = initialize_cameras()

    detector = create_detector()

    camera_by_name = {
        c["name"]: c for c in cameras
    }

    samples = []

    state = {
        "frozen": False,
        "snapshots": {},
        "marker": None,
        "points": []
    }

    def on_mouse(event, x, y, flags, name):

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if not state["frozen"]:
            print("Press SPACE first")
            return

        if len(state["points"]) >= 2:
            print("Both points selected")
            return

        snapshot = state["snapshots"].get(
            name
        )

        if snapshot is None:
            return

        try:

            point = pixel_to_board(
                x,
                y,
                snapshot,
                camera_by_name[name]
            )

        except ValueError as error:

            print("Point rejected:", error)
            return

        state["points"].append(point)

        label = f"P{len(state['points'])}"

        print(
            label,
            "Board coordinates [cm]:",
            np.round(
                np.asarray(
                    point["position_m"]
                ) * 100,
                2
            )
        )

    try:

        for camera in cameras:

            name = camera["name"]

            cv2.namedWindow(
                name,
                cv2.WINDOW_AUTOSIZE
            )

            cv2.setMouseCallback(
                name,
                on_mouse,
                name
            )

        print("\nSPACE: freeze and measure")
        print("Click P1, then P2")
        print("C: save | R: reset | Q: quit")
        print("Robot must remain stationary")

        while True:

            for camera in cameras:

                name = camera["name"]

                if state["frozen"]:

                    frame = state[
                        "snapshots"
                    ].get(name)

                else:

                    frame = read_frame(
                        camera, detector
                    )

                    camera["latest"] = frame

                if frame is None:
                    continue

                view = frame["image"].copy()

                marker = frame["marker"]

                if marker is not None:

                    cv2.polylines(
                        view,
                        [
                            marker["corners"]
                            .astype(np.int32)
                        ],
                        True,
                        (0, 255, 0),
                        2
                    )

                    cv2.drawFrameAxes(
                        view,
                        camera["K"],
                        camera["D"],
                        marker["rvec"],
                        marker["tvec"],
                        0.15,
                        2
                    )

                for i, point in enumerate(
                    state["points"]
                ):

                    if point["camera"] != name:
                        continue

                    x, y = point["pixel"]

                    color = (
                        (255, 0, 0)
                        if i == 0
                        else (0, 255, 0)
                    )

                    cv2.circle(
                        view,
                        (x, y),
                        6,
                        color,
                        -1
                    )

                    cv2.putText(
                        view,
                        f"P{i+1}",
                        (x+10, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    )

                mode = (
                    "FROZEN"
                    if state["frozen"]
                    else "LIVE"
                )

                status = (
                    f"{mode} | "
                    f"Points: {len(state['points'])}/2"
                )

                cv2.putText(
                    view,
                    status,
                    (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    view,
                    (
                        "Marker 22 detected"
                        if marker is not None
                        else "Marker 22 not visible"
                    ),
                    (15, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                cv2.imshow(name, view)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            elif key == ord("r"):

                state["frozen"] = False
                state["snapshots"] = {}
                state["marker"] = None
                state["points"] = []

                print("Reset. Live view resumed.")

            elif key == ord(" "):

                if state["frozen"]:
                    continue

                try:

                    snapshots, marker = (
                        capture_stationary_pose(
                            cameras,
                            detector
                        )
                    )

                except RuntimeError as error:

                    print("Capture rejected:", error)
                    continue

                state["snapshots"] = snapshots
                state["marker"] = marker
                state["points"] = []
                state["frozen"] = True

                print(
                    "\nFrozen. Click P1 and P2."
                )

            elif key == ord("c"):

                if (
                    not state["frozen"]
                    or len(state["points"]) != 2
                    or state["marker"] is None
                ):

                    print(
                        "Freeze and select "
                        "both points first"
                    )

                    continue

                near, far = state["points"]

                p1 = np.asarray(
                    near["position_m"]
                )

                p2 = np.asarray(
                    far["position_m"]
                )

                distance = np.linalg.norm(
                    p2 - p1
                )

                if distance < MIN_POINT_DISTANCE_M:

                    print(
                        "Points too close:",
                        distance * 1000,
                        "mm. Press r and retry."
                    )

                    continue

                direction_board = normalize(
                    p2 - p1
                )

                marker_rotation = np.asarray(
                    state["marker"]["rotation"]
                )

                direction_marker = normalize(
                    marker_rotation.T
                    @ direction_board
                )

                print(
                    "\nP1-P2 distance [cm]:",
                    round(distance * 100, 2)
                )

                print(
                    "Local pointing direction:",
                    np.round(direction_marker, 4)
                )

                try:
                    angles = read_servo_angles()

                except ValueError as error:
                    print(error)
                    continue

                confirmation = input(
                    "Robot was stationary and P2 "
                    "points forward? [y/N]: "
                ).strip().lower()

                if confirmation != "y":
                    continue

                sample = {
                    "pose_index": len(samples),

                    "servo_angles": angles,

                    "timestamp": time.time(),

                    "world_poses": {
                        "gripper_light":
                            state["marker"]
                    },

                    "point_near_board_m":
                        p1.tolist(),

                    "point_far_board_m":
                        p2.tolist(),

                    "pointing_axis_marker":
                        direction_marker.tolist(),

                    "reference_points": {
                        "P1": near,
                        "P2": far
                    }
                }

                samples.append(sample)

                save_samples(samples)

                print(
                    "Measurement count:",
                    len(samples)
                )

                state["frozen"] = False
                state["snapshots"] = {}
                state["marker"] = None
                state["points"] = []

                print(
                    "Ready for next stationary pose"
                )

    finally:

        for camera in cameras:

            try:
                camera["pipeline"].stop()

            except Exception as error:
                print("Cleanup:", error)

        cv2.destroyAllWindows()

        print(
            "\nRecorded measurements:",
            len(samples)
        )


if __name__ == "__main__":
    main()
