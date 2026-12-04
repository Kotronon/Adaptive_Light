"""Click the four inner tape corners to define the hand tracking area."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

from marker_base_frame import point_in_base_frame
from workspace import WORKSPACE_FILE, workspace_geometry


def main():
    import cv2
    import hand_tracking as tracking
    from charuco_calibration import camera_to_board, load_camera_calibration
    from test_static_hand_follow import average_base_reference, marker_pose_in_board

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=1, help="Camera showing all four tape corners (1 or 2)")
    args = parser.parse_args()

    _, cameras = tracking.initialize_cameras()
    try:
        if not 1 <= args.camera <= len(cameras):
            raise ValueError(f"Camera {args.camera} unavailable")
        if not load_camera_calibration(cameras):
            raise RuntimeError("Calibrate cameras first in hand_tracking.py with c")

        selected = cameras[args.camera - 1]
        base_observations = []
        base_camera = None
        base_reference = None
        corners_board = []
        state = {"image": None, "depth": None, "scale": 1.0, "pixels": [],
                 "message": "Click an inner corner of the yellow border"}
        window = "Workspace: inner tape corners"
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

        def on_click(event, x, y, flags, userdata):
            if event != cv2.EVENT_LBUTTONDOWN or len(corners_board) >= 4:
                return
            image, depth = state["image"], state["depth"]
            if image is None or depth is None:
                state["message"] = "Waiting for camera image and depth"
                return
            u, v = int(x / state["scale"]), int(y / state["scale"])
            if not (0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]):
                state["message"] = "Click inside the camera image"
                return
            patch = depth[max(0, v - 5):v + 6, max(0, u - 5):u + 6]
            valid = patch[(patch >= 250) & (patch <= 3000)]
            if len(valid) < 15:
                state["message"] = "No depth here: click slightly inside the tape"
                print(state["message"])
                return
            point_camera = tracking.pixel_to_3d(u, v, float(np.median(valid)),
                                                selected["K"], selected["D"])
            point_board = camera_to_board(point_camera, selected)
            corners_board.append(point_board.tolist())
            state["pixels"].append((selected["name"], u, v))
            state["message"] = f"Corner {len(corners_board)}/4 captured"
            print(state["message"], "in board frame [m]:", np.round(point_board, 3))

        cv2.setMouseCallback(window, on_click)
        print("Click the four INNER corners of the yellow tape in order around the area.")
        print("Marker 20 is needed for saving, but you can click the corners first.")
        print("Press 1/2 to switch cameras, s to save, r to reset corners, q to quit.")

        while True:
            for camera in cameras:
                frames = camera["pipeline"].wait_for_frames(100)
                if frames is None:
                    continue
                aligned = camera["align_filter"].process(frames)
                if aligned is None:
                    continue
                aligned = aligned.as_frame_set()
                color_frame, depth_frame = aligned.get_color_frame(), aligned.get_depth_frame()
                if not color_frame or not depth_frame:
                    continue
                image = tracking.frame_to_bgr(color_frame)
                depth = tracking.frame_to_depth(depth_frame)
                if image.shape[:2] != depth.shape:
                    continue
                camera["last_image"] = image
                camera["last_depth_mm"] = depth
                if camera["K"] is None:
                    camera["K"], camera["D"] = tracking.get_intrinsics(
                        camera["pipeline"].get_camera_param()
                    )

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
                        print("Base marker 20 ready")
                    except RuntimeError as error:
                        print(error)
                        base_observations.clear()
                        base_camera = None

            image = selected.get("last_image")
            depth = selected.get("last_depth_mm")
            if image is not None and depth is not None:
                state["image"], state["depth"] = image, depth
                scale = min(1.0, 1200 / image.shape[1], 800 / image.shape[0])
                state["scale"] = scale
                view = cv2.resize(image, None, fx=scale, fy=scale)
                status = "Marker 20 ready" if base_reference else "Show marker 20"
                cv2.putText(view, status, (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                            0.75, (0, 255, 0) if base_reference else (0, 0, 255), 2)
                cv2.putText(view, f"{selected['name']} | corners: {len(corners_board)}/4 | 1/2 switch, s save, r reset, q quit",
                            (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.putText(view, state["message"], (20, 101), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (0, 0, 255), 2)
                pixels = [
                    (index, (int(u * scale), int(v * scale)))
                    for index, (name, u, v) in enumerate(state["pixels"])
                    if name == selected["name"]
                ]
                for index, pixel in pixels:
                    cv2.circle(view, pixel, 7, (0, 0, 255), -1)
                    cv2.putText(view, str(index + 1), (pixel[0] + 8, pixel[1] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                if len(pixels) == 4:
                    locations = [pixel for _, pixel in pixels]
                    for start, end in zip(locations, locations[1:] + locations[:1]):
                        cv2.line(view, start, end, (0, 0, 255), 2)
                cv2.imshow(window, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return
            if ord("1") <= key < ord("1") + len(cameras):
                selected = cameras[key - ord("1")]
                print("Showing", selected["name"])
            if key == ord("r"):
                corners_board.clear()
                state["pixels"].clear()
                state["message"] = "Corners cleared"
                print("Corners cleared")
            if key == ord("s"):
                if len(corners_board) != 4:
                    state["message"] = "Click all four corners first"
                    print(state["message"])
                    continue
                if base_reference is None:
                    state["message"] = "Marker 20 not detected: show it to a camera before saving"
                    print(state["message"])
                    continue
                corners_base = [
                    point_in_base_frame(point, base_reference).tolist()
                    for point in corners_board
                ]
                try:
                    _, _, _, _, points_2d = workspace_geometry(corners_base)
                except ValueError as error:
                    state["message"] = str(error)
                    print(error)
                    continue
                data = {
                    "coordinate_frame": "base_marker_20",
                    "description": "Hand tracking footprint inside yellow tape from IMG_1268.HEIC",
                    "corners_base_m": corners_base,
                    "camera_extrinsics_sha256": hashlib.sha256(
                        Path(__file__).with_name("camera_extrinsics.json").read_bytes()
                    ).hexdigest(),
                    "base_reference_board_frame": base_reference,
                    "area_m2": float(0.5 * abs(np.dot(points_2d[:, 0], np.roll(points_2d[:, 1], -1))
                                                - np.dot(points_2d[:, 1], np.roll(points_2d[:, 0], -1)))),
                }
                if WORKSPACE_FILE.exists():
                    backup = WORKSPACE_FILE.with_name(
                        f"workspace_base_{time.strftime('%Y%m%d_%H%M%S')}.json"
                    )
                    shutil.copy2(WORKSPACE_FILE, backup)
                WORKSPACE_FILE.write_text(json.dumps(data, indent=2))
                print("Saved workspace:", WORKSPACE_FILE)
                return
    finally:
        for camera in cameras:
            camera["hand_detector"].close()
            camera["pipeline"].stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
