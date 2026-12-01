"""ChArUco calibration for a shared camera coordinate system."""

import json
from pathlib import Path

import cv2
import numpy as np


BOARD_SIZE = (6, 4)
SQUARE_LENGTH_M = 0.09
MARKER_LENGTH_M = 0.07
CALIBRATION_FILE = Path(__file__).with_name(
    "camera_extrinsics.json"
)

DICTIONARY_NAMES = (
    "DICT_4X4_50",
    "DICT_4X4_100",
    "DICT_4X4_250",
    "DICT_4X4_1000",
    "DICT_5X5_50",
    "DICT_5X5_100",
    "DICT_5X5_250",
    "DICT_5X5_1000",
    "DICT_6X6_50",
    "DICT_6X6_100",
    "DICT_6X6_250",
    "DICT_6X6_1000",
    "DICT_7X7_50",
    "DICT_7X7_100",
    "DICT_7X7_250",
    "DICT_7X7_1000",
    "DICT_ARUCO_ORIGINAL",
)


def _detect_board_pose(
    image,
    camera_matrix,
    distortion,
    dictionary_names=DICTIONARY_NAMES,
    legacy_pattern=False,
    diagnostics=None,
):
    aruco = cv2.aruco
    best = None

    for dictionary_name in dictionary_names:
        dictionary_id = getattr(aruco, dictionary_name, None)
        if dictionary_id is None:
            continue

        dictionary = aruco.getPredefinedDictionary(dictionary_id)
        board = aruco.CharucoBoard(
            BOARD_SIZE,
            SQUARE_LENGTH_M,
            MARKER_LENGTH_M,
            dictionary,
        )
        if hasattr(board, "setLegacyPattern"):
            board.setLegacyPattern(legacy_pattern)
        detector = aruco.CharucoDetector(board)
        corners, corner_ids, marker_corners, marker_ids = (
            detector.detectBoard(image)
        )

        corner_count = 0 if corner_ids is None else len(corner_ids)
        marker_count = 0 if marker_ids is None else len(marker_ids)
        if diagnostics is not None:
            diagnostics.append({
                "dictionary": dictionary_name,
                "legacy_pattern": legacy_pattern,
                "marker_count": marker_count,
                "corner_count": corner_count,
            })
        if corner_count < 6 or marker_count < 4:
            continue

        object_points, image_points = board.matchImagePoints(
            corners, corner_ids
        )
        solved, rotation, translation = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not solved:
            continue

        projected, _ = cv2.projectPoints(
            object_points,
            rotation,
            translation,
            camera_matrix,
            distortion,
        )
        error = float(
            np.sqrt(
                np.mean(
                    np.sum(
                        (projected.reshape(-1, 2)
                         - image_points.reshape(-1, 2)) ** 2,
                        axis=1,
                    )
                )
            )
        )

        candidate = {
            "dictionary": dictionary_name,
            "corner_count": corner_count,
            "marker_count": marker_count,
            "reprojection_error": error,
            "rotation": rotation.reshape(3),
            "translation": translation.reshape(3),
        }

        if best is None or (
            candidate["corner_count"],
            candidate["marker_count"],
            -candidate["reprojection_error"],
        ) > (
            best["corner_count"],
            best["marker_count"],
            -best["reprojection_error"],
        ):
            best = candidate

    if best is None:
        raise ValueError(
            "ChArUco-Ecken nicht ausreichend erkannt. "
            "Mindestens 4 Marker und 6 Ecken erforderlich."
        )

    return best


def calibrate_cameras(cameras):
    if len(cameras) < 2:
        raise ValueError("Fuer die Mehrkamera-Kalibrierung werden zwei Kameras benoetigt.")

    for camera in cameras:
        if camera.get("last_image") is None or camera["K"] is None:
            raise ValueError(
                f"{camera['name']}: Noch kein gueltiges Kamerabild vorhanden."
            )

    best_poses = None
    best_score = None
    selected_dictionary = None
    selected_legacy_pattern = False
    detection_stats = {camera["name"]: [] for camera in cameras}

    for dictionary_name in DICTIONARY_NAMES:
        for legacy_pattern in (False, True):
            poses = []
            all_cameras_detected = True
            for camera in cameras:
                diagnostics = []
                try:
                    pose = _detect_board_pose(
                        camera["last_image"],
                        camera["K"],
                        camera["D"],
                        (dictionary_name,),
                        legacy_pattern,
                        diagnostics,
                    )
                    poses.append(pose)
                except ValueError:
                    detection_stats[camera["name"]].extend(
                        diagnostics
                    )
                    all_cameras_detected = False

            if not all_cameras_detected:
                continue

            score = (
                sum(pose["corner_count"] for pose in poses),
                sum(pose["marker_count"] for pose in poses),
                -sum(pose["reprojection_error"] for pose in poses),
            )
            if best_score is None or score > best_score:
                best_poses = poses
                best_score = score
                selected_dictionary = dictionary_name
                selected_legacy_pattern = legacy_pattern

    if best_poses is None:
        details = []
        for camera in cameras:
            stats = detection_stats[camera["name"]]
            if stats:
                best_stats = max(
                    stats,
                    key=lambda item: (
                        item["corner_count"],
                        item["marker_count"],
                    ),
                )
                details.append(
                    f"{camera['name']}: best {best_stats['dictionary']} "
                    f"(legacy={best_stats['legacy_pattern']}) found "
                    f"{best_stats['marker_count']} marker(s), "
                    f"{best_stats['corner_count']} ChArUco-Ecke(n)"
                )
        raise ValueError(
            "Board nicht in beiden Kameras sicher erkannt. "
            + "; ".join(details)
            + ". Erwartet werden mindestens 4 Marker und 6 Ecken."
        )

    calibrations = {}
    for camera, pose in zip(cameras, best_poses):
        camera["board_to_camera_rvec"] = pose["rotation"]
        camera["board_to_camera_tvec"] = pose["translation"]
        camera["world_position"] = None
        calibrations[camera["name"]] = {
            "rotation": pose["rotation"].tolist(),
            "translation": pose["translation"].tolist(),
            "dictionary": selected_dictionary,
            "legacy_pattern": selected_legacy_pattern,
            "detected_markers": pose["marker_count"],
            "detected_corners": pose["corner_count"],
            "reprojection_error_px": pose["reprojection_error"],
        }
        print(
            f"{camera['name']}: Board erkannt mit "
            f"{pose['dictionary']} "
            f"(legacy={selected_legacy_pattern}), "
            f"{pose['corner_count']} Ecken, "
            f"Fehler {pose['reprojection_error']:.2f} px"
        )

    data = {
        "board": {
            "squares_x": BOARD_SIZE[0],
            "squares_y": BOARD_SIZE[1],
            "square_length_m": SQUARE_LENGTH_M,
            "marker_length_m": MARKER_LENGTH_M,
            "world_frame": "charuco_board",
        },
        "cameras": calibrations,
    }
    CALIBRATION_FILE.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )
    print(f"Kamerakalibrierung gespeichert: {CALIBRATION_FILE}")


def load_camera_calibration(cameras):
    if not CALIBRATION_FILE.exists():
        return False

    data = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
    saved_cameras = data.get("cameras", {})
    loaded_count = 0

    for camera in cameras:
        pose = saved_cameras.get(camera["name"])
        if pose is None:
            continue
        camera["board_to_camera_rvec"] = np.asarray(
            pose["rotation"], dtype=np.float64
        )
        camera["board_to_camera_tvec"] = np.asarray(
            pose["translation"], dtype=np.float64
        )
        loaded_count += 1

    if loaded_count:
        print(
            f"Kamerakalibrierung geladen: {loaded_count} Kamera(n) "
            f"aus {CALIBRATION_FILE}"
        )
    return loaded_count == len(cameras)


def camera_to_board(point_camera, camera):
    rotation, _ = cv2.Rodrigues(camera["board_to_camera_rvec"])
    translation = camera["board_to_camera_tvec"]
    return rotation.T @ (np.asarray(point_camera) - translation)


def project_board_point(point_board, camera):
    camera_matrix = np.asarray(
        camera["K"], dtype=np.float64
    ).reshape(3, 3)
    distortion = np.asarray(
        camera["D"], dtype=np.float64
    ).reshape(-1)
    rotation = np.asarray(
        camera["board_to_camera_rvec"], dtype=np.float64
    ).reshape(3, 1)
    translation = np.asarray(
        camera["board_to_camera_tvec"], dtype=np.float64
    ).reshape(3, 1)

    projected, _ = cv2.projectPoints(
        np.asarray(point_board, dtype=np.float64).reshape(1, 3),
        rotation,
        translation,
        camera_matrix,
        distortion,
    )
    return tuple(np.round(projected.reshape(2)).astype(int))