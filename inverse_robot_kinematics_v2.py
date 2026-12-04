"""Conservative V2 lookup among measured Braccio calibration configurations."""

import json
import hashlib
from pathlib import Path

import numpy as np

from robot_kinematics import forward_kinematics, data as model_data


ROOT = Path(__file__).resolve().parent


def solve_inverse_v2(target_base_m):
    if model_data.get("coordinate_frame") != "base_marker_20":
        raise RuntimeError("V2 model must use base_marker_20 coordinates")

    target = np.asarray(target_base_m, dtype=float)
    if target.shape != (3,) or not np.all(np.isfinite(target)):
        raise ValueError("Target must be a finite XYZ position in base marker 20 frame")

    source = ROOT / model_data["input"]
    source_bytes = source.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != model_data.get("input_sha256"):
        raise RuntimeError("V2 calibration data changed since model fitting")
    samples = json.loads(source_bytes)["samples"]
    excluded = set(model_data.get("excluded_pose_indices", []))
    candidates = []

    for sample in samples:
        if sample["pose_index"] in excluded:
            continue
        gripper = sample["world_poses"].get("gripper_light")
        if gripper is None or np.linalg.norm(gripper["std_m"]) * 1000 > 30:
            continue
        angles = sample["servo_angles"]
        predicted = forward_kinematics(angles)
        error_mm = float(np.linalg.norm(predicted - target) * 1000)
        candidates.append((error_mm, sample["pose_index"], angles, predicted))

    if not candidates:
        raise RuntimeError("No measured V2 servo configurations available")

    error_mm, index, angles, predicted = min(candidates, key=lambda x: x[0])
    return {
        "pose_index": index,
        "servo_angles": angles,
        "predicted_position_base_m": predicted.tolist(),
        "predicted_target_error_mm": error_mm,
    }
