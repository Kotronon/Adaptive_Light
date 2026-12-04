
"""
Local visual servoing for Braccio pointing control.

Returns joint correction proposals only.
Does not communicate with the Arduino.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent

AXIS_FILE = ROOT / "pointing_axis_calibration.json"
JACOBIAN_FILE = ROOT / "local_jacobian.json"

MIN_HAND_DISTANCE_M = 0.15

MAX_STEP_DEG = 2.0

DEADBAND_DEG = 3.0

GAIN = 0.4

DAMPING = 0.005

MIN_ANGLES = np.array([60, 65, 65, 65, 65])
MAX_ANGLES = np.array([120, 115, 115, 115, 115])


def normalize(vector):

    vector = np.asarray(vector, dtype=float)

    norm = np.linalg.norm(vector)

    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("Invalid vector")

    return vector / norm


def angle_between_deg(a, b):

    return float(np.degrees(np.arccos(
        np.clip(
            np.dot(normalize(a), normalize(b)),
            -1.0,
            1.0
        )
    )))


class PointingController:

    def __init__(self):

        axis = json.loads(AXIS_FILE.read_text())

        jacobian = json.loads(
            JACOBIAN_FILE.read_text()
        )

        axis_hash = hashlib.sha256(
            AXIS_FILE.read_bytes()
        ).hexdigest()

        if (
            axis_hash
            != jacobian["axis_calibration_sha256"]
        ):
            raise RuntimeError(
                "Pointing axis changed after "
                "Jacobian calibration"
            )

        if not axis["validation"]["axis_consistent"]:
            raise RuntimeError(
                "Pointing axis inconsistent"
            )

        if (
            jacobian.get("coordinate_frame")
            != "base_marker_20"
        ):
            raise RuntimeError("Invalid frame")

        self.axis = normalize(
            axis["pointing_axis_marker"]
        )

        self.offset = np.asarray(
            axis["pointing_line_offset_marker_m"]
        )

        self.J_direction = np.asarray(
            jacobian["direction_jacobian_per_deg"]
        )

        self.J_line = np.asarray(
            jacobian["line_jacobian_m_per_deg"]
        )

        self.reference = np.asarray(
            jacobian["reference_angles"][:5]
        )

        self.local_radius = float(
            jacobian["local_radius_deg"]
        )

    def calculate_step(
        self,
        hand_position,
        marker_position,
        marker_rotation,
        current_angles
    ):

        hand = np.asarray(hand_position, dtype=float)
        marker = np.asarray(marker_position, dtype=float)
        rotation = np.asarray(marker_rotation, dtype=float)

        current = np.asarray(
            current_angles[:5],
            dtype=float
        )

        status = {
            "valid": False
        }

        if (
            hand.shape != (3,)
            or marker.shape != (3,)
            or rotation.shape != (3, 3)
            or current.shape != (5,)
            or not all(
                np.all(np.isfinite(x))
                for x in (hand, marker, rotation, current)
            )
        ):
            status["reason"] = "Invalid input"
            return None, status

        if (
            not np.allclose(
                rotation.T @ rotation,
                np.eye(3),
                atol=1e-3
            )
            or not np.isclose(
                np.linalg.det(rotation), 1.0, atol=1e-3
            )
        ):
            status["reason"] = "Invalid marker rotation"
            return None, status

        if np.any(
            np.abs(current - self.reference)
            > self.local_radius
        ):
            status["reason"] = (
                "Outside local calibration region"
            )
            return None, status

        line_point = (
            marker + rotation @ self.offset
        )

        direction = normalize(
            rotation @ self.axis
        )

        target_vector = hand - line_point

        distance = float(
            np.linalg.norm(target_vector)
        )

        marker_distance = float(
            np.linalg.norm(hand - marker)
        )

        if (
            marker_distance < MIN_HAND_DISTANCE_M
            or distance < MIN_HAND_DISTANCE_M
        ):
            status["reason"] = "Target too close"
            return None, status

        desired = normalize(target_vector)

        error_deg = angle_between_deg(
            direction, desired
        )

        projection_length = np.dot(
            target_vector, direction
        )

        closest = (
            line_point
            + max(0.0, projection_length) * direction
        )

        pointing_error_mm = float(
            np.linalg.norm(
                hand - closest
            ) * 1000
        )

        status.update({
            "angular_error_deg": error_deg,
            "pointing_error_mm": pointing_error_mm,
            "marker_distance_mm": marker_distance * 1000,
            "current_direction": direction.tolist(),
            "desired_direction": desired.tolist(),
            "line_point_m": line_point.tolist()
        })

        if error_deg <= DEADBAND_DEG:

            status["valid"] = True
            status["reason"] = "ALIGNED"

            return list(current_angles), status

        # A local linear controller should not
        # attempt very large orientation changes.
        if error_deg > 60:

            status["reason"] = (
                "Initial pointing error too large"
            )
            return None, status

        error = desired - direction

        # The target direction changes when the
        # pointing line origin moves.
        projector = (
            np.eye(3)
            - np.outer(desired, desired)
        )

        J_effective = (
            self.J_direction
            + projector @ self.J_line / distance
        )

        singular_values = np.linalg.svd(
            J_effective,
            compute_uv=False
        )

        if singular_values[1] < 1e-4:

            status["reason"] = (
                "Insufficient local directional control"
            )

            return None, status

        # Damped least-squares correction.
        dq = J_effective.T @ np.linalg.solve(
            J_effective @ J_effective.T
            + DAMPING**2 * np.eye(3),
            GAIN * error
        )

        max_change = np.max(np.abs(dq))

        if max_change > MAX_STEP_DEG:

            dq *= MAX_STEP_DEG / max_change

        lower = np.maximum(
            MIN_ANGLES,
            self.reference - self.local_radius
        )

        upper = np.minimum(
            MAX_ANGLES,
            self.reference + self.local_radius
        )

        next_angles = np.clip(
            current + dq,
            lower,
            upper
        )

        next_angles = np.round(
            next_angles
        ).astype(int)

        actual_step = next_angles - current

        if not np.any(actual_step):

            status["reason"] = (
                "Correction below servo resolution "
                "or local limits reached"
            )

            return None, status

        # Check that the local linear model
        # predicts an improvement.
        next_line = (
            line_point + self.J_line @ actual_step
        )

        next_direction = normalize(
            direction
            + self.J_direction @ actual_step
        )

        next_desired = normalize(
            hand - next_line
        )

        next_error = angle_between_deg(
            next_direction,
            next_desired
        )

        if next_error >= error_deg:

            status["reason"] = (
                "Correction not predicted to improve"
            )

            return None, status

        status.update({
            "valid": True,
            "reason": "CORRECTION",
            "delta_angles_deg": actual_step.tolist(),
            "predicted_next_error_deg": next_error
        })

        return next_angles.tolist() + [73], status
