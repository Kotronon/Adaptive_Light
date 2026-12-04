"""Camera-guided calibration of the two pan/tilt spot assemblies.

For every commanded servo pair, click the light spot center in the camera view.
The saved affine models map normalized workspace coordinates to servo angles.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from workspace import WORKSPACE_FILE, workspace_geometry, load_workspace


ROOT = Path(__file__).resolve().parent
OUTPUT_FILE = ROOT / "spot_servo_calibration.json"
CAMERA_EXTRINSICS_FILE = ROOT / "camera_extrinsics.json"
ANGLE_MIN = 40
ANGLE_MAX = 120
SPOT_ANGLE_LIMITS = {1: (40, 120), 2: (10, 170)}
CENTER_ANGLE = 90


def open_arduino(port):
    import serial

    arduino = serial.Serial()
    arduino.port = port
    arduino.baudrate = 115200
    arduino.timeout = 0.2
    # Keep DTR/RTS low where the USB/serial driver honors it.
    arduino.dtr = False
    arduino.rts = False
    arduino.open()
    return arduino


def wait_for_ping(arduino, timeout_s=30.0):
    deadline = time.monotonic() + timeout_s
    next_ping = time.monotonic()
    while time.monotonic() < deadline:
        now = time.monotonic()
        if now >= next_ping:
            arduino.write(b"PING\n")
            arduino.flush()
            next_ping = now + 1.0
        while arduino.in_waiting:
            line = arduino.readline().decode("utf-8", errors="replace").strip()
            if not line:
                continue
            print("Arduino startup:" if line == "READY" else "Arduino:", line)
            if line == "PONG":
                return
            if line == "READY":
                next_ping = time.monotonic()
        time.sleep(0.01)
    raise TimeoutError("Arduino did not answer PING after startup")


def send_spot_target(arduino, spot_id, pan, tilt, timeout_s=5.0):
    command = f"SPOT,{spot_id},{pan},{tilt}"
    arduino.write((command + "\n").encode("ascii"))
    arduino.flush()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        line = arduino.readline().decode("utf-8", errors="replace").strip()
        if not line:
            continue
        print("Arduino:", line)
        if line == "SPOT_OK":
            return
        if line.startswith(("SPOT_", "ERROR", "UNKNOWN_COMMAND")):
            raise RuntimeError(f"{command}: {line}")
    raise TimeoutError(f"No SPOT_OK for {command}")


def capture_color(camera, tracking, cv2):
    frames = camera["pipeline"].wait_for_frames(100)
    if frames is None:
        return None
    aligned = camera["align_filter"].process(frames)
    if aligned is None:
        return None
    aligned = aligned.as_frame_set()
    if aligned is None:
        return None
    color = aligned.get_color_frame()
    if not color:
        return None
    return tracking.frame_to_bgr(color)


def project_workspace_to_camera(workspace, camera, project_board_point, cv2):
    base_pose = workspace["base_reference_board_frame"]
    origin_board = np.asarray(base_pose["position"], dtype=float)
    rotation_board_to_base = np.asarray(base_pose["rotation"], dtype=float)
    corners_base = np.asarray(workspace["corners_base_m"], dtype=float)
    corners_board = (rotation_board_to_base @ corners_base.T).T + origin_board
    pixels = np.asarray(
        [project_board_point(point, camera) for point in corners_board],
        dtype=np.float32,
    )
    return pixels


def normalize_workspace_point(point_uv, corners_2d):
    mins = np.min(corners_2d, axis=0)
    maxs = np.max(corners_2d, axis=0)
    span = maxs - mins
    if np.any(span < 1e-6):
        raise ValueError("Workspace extent is too small for calibration")
    return 2.0 * (np.asarray(point_uv, dtype=float) - mins) / span - 1.0


def make_sample_grid(pan_angles, tilt_angles, center_pan, center_tilt):
    pairs = [(pan, tilt) for tilt in tilt_angles for pan in pan_angles]
    # Start at the aimed center position, then visit the closest remaining command.
    center_pair = (center_pan, center_tilt)
    ordered = [center_pair] if center_pair in pairs else []
    remaining = [pair for pair in pairs if pair not in ordered]
    while remaining:
        current = ordered[-1] if ordered else center_pair
        next_pair = min(
            remaining,
            key=lambda pair: (pair[0] - current[0]) ** 2 + (pair[1] - current[1]) ** 2,
        )
        ordered.append(next_pair)
        remaining.remove(next_pair)
    return ordered


def workspace_center_pixel(workspace, camera, project_board_point):
    origin, _, axis_u, axis_v, corners_2d = workspace_geometry(
        workspace["corners_base_m"]
    )
    local_center = (np.min(corners_2d, axis=0) + np.max(corners_2d, axis=0)) / 2.0
    center_base = origin + axis_u * local_center[0] + axis_v * local_center[1]
    base_pose = workspace["base_reference_board_frame"]
    center_board = (
        np.asarray(base_pose["rotation"], dtype=float) @ center_base
        + np.asarray(base_pose["position"], dtype=float)
    )
    return project_board_point(center_board, camera)


def aim_spot_center(arduino, spot_id, camera, tracking, cv2, state,
                    polygon_pixels, center_pixel, start_pan=90,
                    start_tilt=90, step_deg=1, angle_min=ANGLE_MIN,
                    angle_max=ANGLE_MAX):
    pan, tilt = start_pan, start_tilt
    send_spot_target(arduino, spot_id, pan, tilt)
    print(
        f"Aim spot {spot_id} at the green workspace center. "
        f"a/d changes tilt and w/s changes pan by {step_deg} degree(s); "
        "c confirms, q cancels."
    )

    while True:
        image = capture_color(camera, tracking, cv2)
        if image is None:
            continue
        scale = min(1.0, 1200 / image.shape[1], 800 / image.shape[0])
        state["scale"] = scale
        view = image.copy()
        cv2.polylines(
            view, [polygon_pixels.astype(np.int32).reshape(-1, 1, 2)],
            True, (0, 255, 0), 2,
        )
        cv2.drawMarker(view, center_pixel, (255, 0, 255), cv2.MARKER_CROSS, 30, 2)
        cv2.putText(view, f"Aiming spot {spot_id}: pan={pan}, tilt={tilt}", (20, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(
            view,
            f"a/d=tilt -/+ | w/s=pan +/- ({step_deg} deg) | c=confirm | q=quit",
            (20, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2,
        )
        cv2.imshow("Spot servo calibration", cv2.resize(view, None, fx=scale, fy=scale))

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return None
        if key == ord("c"):
            return pan, tilt

        next_pan, next_tilt = pan, tilt
        if key == ord("a"):
            next_tilt -= step_deg
        elif key == ord("d"):
            next_tilt += step_deg
        elif key == ord("w"):
            next_pan += step_deg
        elif key == ord("s"):
            next_pan -= step_deg
        else:
            continue

        next_pan = int(np.clip(next_pan, angle_min, angle_max))
        next_tilt = int(np.clip(next_tilt, angle_min, angle_max))
        if (next_pan, next_tilt) != (pan, tilt):
            send_spot_target(arduino, spot_id, next_pan, next_tilt)
            pan, tilt = next_pan, next_tilt


def collect_clicked_spot(window, camera, tracking, cv2, state, polygon_pixels,
                         homography, K, D, corners_2d, spot_id, pan, tilt):
    state["pixel"] = None
    state["message"] = f"Spot {spot_id}, Pan {pan}, Tilt {tilt}: click light center, then press c"

    while True:
        image = capture_color(camera, tracking, cv2)
        if image is None:
            continue
        state["image_shape"] = image.shape[:2]
        scale = min(1.0, 1200 / image.shape[1], 800 / image.shape[0])
        state["scale"] = scale

        view = image.copy()
        cv2.polylines(
            view, [polygon_pixels.astype(np.int32).reshape(-1, 1, 2)],
            True, (0, 255, 0), 2,
        )
        if state["pixel"] is not None:
            cv2.drawMarker(view, state["pixel"], (0, 0, 255), cv2.MARKER_CROSS, 24, 2)

        cv2.putText(view, f"Spot {spot_id} | pan={pan} tilt={tilt}", (20, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(view, state["message"], (20, 64), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 255), 2)
        cv2.putText(view, "Click center, c=save, r=reclick, n=skip, q=quit",
                    (20, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow(window, cv2.resize(view, None, fx=scale, fy=scale))

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return "quit", None
        if key == ord("r"):
            state["pixel"] = None
            state["message"] = "Click the spot center again"
        elif key == ord("n"):
            return "skip", None
        elif key == ord("c"):
            pixel = state["pixel"]
            if pixel is None:
                state["message"] = "Click the light spot first"
                continue
            inside = cv2.pointPolygonTest(
                polygon_pixels.astype(np.float32).reshape(-1, 1, 2),
                (float(pixel[0]), float(pixel[1])), False,
            )
            if inside < 0:
                state["message"] = "Click inside the green workspace border"
                continue

            distorted = np.asarray(pixel, dtype=np.float32).reshape(1, 1, 2)
            undistorted = cv2.undistortPoints(distorted, K, D, P=K).reshape(2)
            local = cv2.perspectiveTransform(
                undistorted.reshape(1, 1, 2).astype(np.float32), homography
            ).reshape(2)
            normalized = normalize_workspace_point(local, corners_2d)
            return "saved", {
                "spot_id": int(spot_id),
                "pan_deg": int(pan),
                "tilt_deg": int(tilt),
                "pixel_xy": [int(pixel[0]), int(pixel[1])],
                "workspace_uv_m": local.tolist(),
                "workspace_uv_normalized": normalized.tolist(),
            }


def fit_spot_model(samples):
    if len(samples) < 3:
        raise ValueError("Need at least three captured, non-collinear spot positions per spot")
    uv = np.asarray([sample["workspace_uv_normalized"] for sample in samples], dtype=float)
    design = np.column_stack((np.ones(len(uv)), uv[:, 0], uv[:, 1]))
    if np.linalg.matrix_rank(design) < 3:
        raise ValueError("Samples do not span both workspace axes; capture wider pan/tilt positions")
    angles = np.asarray(
        [[sample["pan_deg"], sample["tilt_deg"]] for sample in samples],
        dtype=float,
    )
    coefficients, _, _, _ = np.linalg.lstsq(design, angles, rcond=None)
    residuals = design @ coefficients - angles
    rmse = np.sqrt(np.mean(residuals ** 2, axis=0))
    return {
        "features": ["bias", "workspace_u_normalized", "workspace_v_normalized"],
        "pan_coefficients_deg": coefficients[:, 0].tolist(),
        "tilt_coefficients_deg": coefficients[:, 1].tolist(),
        "fit_rmse_deg": rmse.tolist(),
        "sample_count": len(samples),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="/dev/cu.usbmodem21201")
    parser.add_argument("--camera", type=int, default=1, help="Camera showing the table (1 or 2)")
    parser.add_argument("--spot-ids", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--pan-offsets", nargs="+", type=int, default=[-5, 0, 5],
                        help="Pan offsets around aimed workspace-center angle")
    parser.add_argument("--tilt-offsets", nargs="+", type=int, default=[-10, 0, 10],
                        help="Tilt offsets around aimed workspace-center angle")
    parser.add_argument("--aim-step", type=int, default=1,
                        help="Degrees per key press during initial center aiming")
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    args = parser.parse_args()

    if any(spot_id not in (1, 2) for spot_id in args.spot_ids):
        parser.error("--spot-ids accepts only 1 and/or 2")
    if len(set(args.pan_offsets)) < 2 or len(set(args.tilt_offsets)) < 2:
        parser.error("Use at least two distinct pan offsets and two distinct tilt offsets")
    if args.aim_step <= 0:
        parser.error("--aim-step must be positive")

    import cv2
    import hand_tracking as tracking
    from charuco_calibration import load_camera_calibration, project_board_point

    workspace = load_workspace()
    expected_hash = workspace.get("camera_extrinsics_sha256")
    current_hash = hashlib.sha256(CAMERA_EXTRINSICS_FILE.read_bytes()).hexdigest()
    if expected_hash != current_hash:
        raise RuntimeError("Workspace and camera extrinsics differ; recalibrate workspace first")

    previous_data = {}
    previous_models = {}
    previous_centers = {}
    previous_samples = {}
    unselected_model_ids = set()
    if args.output.is_file():
        previous_data = json.loads(args.output.read_text(encoding="utf-8"))
        previous_models = previous_data.get("models", {})
        requested_ids = {str(spot_id) for spot_id in args.spot_ids}
        unselected_model_ids = set(previous_models) - requested_ids
        same_calibration_frame = (
            previous_data.get("coordinate_frame")
            == "base_marker_20_workspace_normalized"
            and previous_data.get("workspace_file") == WORKSPACE_FILE.name
            and previous_data.get("camera_extrinsics_sha256") == current_hash
        )
        if not same_calibration_frame:
            if unselected_model_ids:
                raise RuntimeError(
                    "Cannot preserve the unselected spot calibration because its "
                    "workspace or camera calibration differs. Recalibrate both spots."
                )
            previous_data = {}
            previous_models = {}
        else:
            previous_centers = previous_data.get("aimed_center_angles", {})
            previous_samples = previous_data.get("samples", {})

    _, cameras = tracking.initialize_cameras()
    arduino = None
    window = "Spot servo calibration"
    samples_by_spot = {spot_id: [] for spot_id in args.spot_ids}
    centers_by_spot = {}
    models_by_spot = {}
    try:
        if not 1 <= args.camera <= len(cameras):
            raise ValueError(f"Camera {args.camera} unavailable")
        if not load_camera_calibration(cameras):
            raise RuntimeError("Camera calibration missing; run hand_tracking.py calibration first")
        camera = cameras[args.camera - 1]
        camera["K"], camera["D"] = tracking.get_intrinsics(
            camera["pipeline"].get_camera_param()
        )

        _, _, _, _, corners_2d = workspace_geometry(workspace["corners_base_m"])
        polygon_pixels = project_workspace_to_camera(
            workspace, camera, project_board_point, cv2
        )
        center_pixel = workspace_center_pixel(workspace, camera, project_board_point)
        homography = cv2.getPerspectiveTransform(
            cv2.undistortPoints(
                polygon_pixels.reshape(-1, 1, 2), camera["K"], camera["D"], P=camera["K"]
            ).reshape(-1, 2).astype(np.float32),
            corners_2d.astype(np.float32),
        )

        print("This script sends only SPOT commands; no BASE/HOME/ARM commands are sent.")
        print("Opening serial can reset the Uno; Braccio.begin() may move the arm during startup.")
        print("Remove hands and reflective objects from the yellow workspace during calibration.")
        print("For each sample, click the center of the selected spot in the camera window, then press c.")
        if input("Type START when the robot area is clear: ").strip() != "START":
            print("Aborted; no spot targets sent.")
            return

        arduino = open_arduino(args.port)
        wait_for_ping(arduino)
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        state = {"pixel": None, "scale": 1.0, "message": "Waiting for camera"}

        def on_mouse(event, x, y, flags, userdata):
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            scale = state.get("scale", 1.0)
            px, py = int(round(x / scale)), int(round(y / scale))
            state["pixel"] = (px, py)

        cv2.setMouseCallback(window, on_mouse)

        for spot_id in args.spot_ids:
            print(f"\nCalibrating spot {spot_id}")
            angle_min, angle_max = SPOT_ANGLE_LIMITS[spot_id]
            print(
                f"Spot {spot_id} allowed angle range: "
                f"{angle_min}–{angle_max} degrees"
            )
            center_raw = input(
                f"Last good pan,tilt for spot {spot_id} [90,90]: "
            ).strip()
            if center_raw:
                try:
                    start_pan, start_tilt = (
                        int(value.strip()) for value in center_raw.split(",")
                    )
                except ValueError as error:
                    raise ValueError("Enter the center as pan,tilt, e.g. 85,70") from error
            else:
                start_pan, start_tilt = CENTER_ANGLE, CENTER_ANGLE
            if not (angle_min <= start_pan <= angle_max
                    and angle_min <= start_tilt <= angle_max):
                raise ValueError(
                    f"Center angles for spot {spot_id} must be inside firmware "
                    f"limits {angle_min}–{angle_max}"
                )
            aimed_center = aim_spot_center(
                arduino, spot_id, camera, tracking, cv2, state,
                polygon_pixels, center_pixel,
                start_pan=start_pan, start_tilt=start_tilt,
                step_deg=args.aim_step,
                angle_min=angle_min, angle_max=angle_max,
            )
            if aimed_center is None:
                print(
                    "Calibration cancelled. Completed spot calibrations remain "
                    "saved; the current spot was not saved."
                )
                return
            center_pan, center_tilt = aimed_center
            centers_by_spot[spot_id] = [center_pan, center_tilt]
            pan_angles = sorted({center_pan + offset for offset in args.pan_offsets})
            tilt_angles = sorted({center_tilt + offset for offset in args.tilt_offsets})
            if (
                min(pan_angles) < angle_min or max(pan_angles) > angle_max
                or min(tilt_angles) < angle_min or max(tilt_angles) > angle_max
            ):
                raise ValueError(
                    f"Spot {spot_id} center {aimed_center} plus offsets exceeds "
                    f"firmware limits {angle_min}–{angle_max}; "
                    "reduce offsets or re-aim."
                )
            grid = make_sample_grid(pan_angles, tilt_angles, center_pan, center_tilt)
            for index, (pan, tilt) in enumerate(grid, start=1):
                print(f"Sample {index}/{len(grid)}: spot={spot_id}, pan={pan}, tilt={tilt}")
                send_spot_target(arduino, spot_id, pan, tilt)
                time.sleep(0.8)
                outcome, sample = collect_clicked_spot(
                    window, camera, tracking, cv2, state, polygon_pixels,
                    homography, camera["K"], camera["D"], corners_2d,
                    spot_id, pan, tilt,
                )
                if outcome == "quit":
                    print(
                        "Calibration cancelled. Completed spot calibrations remain "
                        "saved; the current spot was not saved."
                    )
                    return
                if outcome == "saved":
                    samples_by_spot[spot_id].append(sample)
                    uv = sample["workspace_uv_normalized"]
                    print("Saved workspace position [u,v]:", np.round(uv, 3))
                else:
                    print("Skipped sample")

            models_by_spot[str(spot_id)] = fit_spot_model(
                samples_by_spot[spot_id]
            )
            models_by_spot[str(spot_id)]["angle_limits_deg"] = {
                "min": angle_min,
                "max": angle_max,
            }
            preserved_ids = set(previous_models) - set(models_by_spot)
            saved_models = {
                key: value for key, value in previous_models.items()
                if key in preserved_ids
            }
            saved_models.update(models_by_spot)
            previous_limits_by_spot = previous_data.get(
                "angle_limits_by_spot", {}
            )
            for saved_id, saved_model in saved_models.items():
                saved_model = dict(saved_model)
                if not isinstance(saved_model.get("angle_limits_deg"), dict):
                    saved_model["angle_limits_deg"] = previous_limits_by_spot.get(
                        saved_id,
                        previous_data.get("angle_limits_deg", {
                            "min": SPOT_ANGLE_LIMITS[int(saved_id)][0],
                            "max": SPOT_ANGLE_LIMITS[int(saved_id)][1],
                        }),
                    )
                saved_models[saved_id] = saved_model
            saved_centers = {
                key: value for key, value in previous_centers.items()
                if key in preserved_ids
            }
            saved_centers.update({
                str(done_id): centers_by_spot[done_id]
                for done_id in centers_by_spot
            })
            saved_samples = {
                key: value for key, value in previous_samples.items()
                if key in preserved_ids
            }
            saved_samples.update({
                str(done_id): samples_by_spot[done_id]
                for done_id in samples_by_spot
                if str(done_id) in models_by_spot
            })
            run_complete = set(map(str, args.spot_ids)).issubset(models_by_spot)
            data = {
                "coordinate_frame": "base_marker_20_workspace_normalized",
                "workspace_file": WORKSPACE_FILE.name,
                "camera_extrinsics_sha256": current_hash,
                "camera": camera["name"],
                "angle_limits_deg": {"min": ANGLE_MIN, "max": ANGLE_MAX},
                "angle_limits_by_spot": {
                    spot_id: model["angle_limits_deg"]
                    for spot_id, model in saved_models.items()
                },
                "pan_offsets_used_deg": args.pan_offsets,
                "tilt_offsets_used_deg": args.tilt_offsets,
                "mapping_type": "affine workspace position to pan/tilt angles",
                "calibration_complete": (
                    run_complete and {"1", "2"}.issubset(saved_models)
                ),
                "requested_spot_ids": sorted(set(args.spot_ids)),
                "settings_by_spot": {
                    **previous_data.get("settings_by_spot", {}),
                    str(spot_id): {
                        "pan_offsets_deg": args.pan_offsets,
                        "tilt_offsets_deg": args.tilt_offsets,
                    },
                },
                "models": saved_models,
                "aimed_center_angles": saved_centers,
                "samples": saved_samples,
            }
            args.output.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print(f"Spot {spot_id} calibration saved:", args.output)

        print("Calibration saved:", args.output)
        for spot_id, model in models_by_spot.items():
            print(f"Spot {spot_id} pan fit RMSE: {model['fit_rmse_deg'][0]:.2f} deg")
            print(f"Spot {spot_id} tilt fit RMSE: {model['fit_rmse_deg'][1]:.2f} deg")
    finally:
        if arduino is not None:
            arduino.close()
        for item in cameras:
            item["hand_detector"].close()
            item["pipeline"].stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
