
import numpy as np

from scipy.optimize import least_squares

from robot_kinematics import forward_kinematics
from workspace import workspace_geometry


HOME = np.array([90, 90, 90, 90, 90, 73])

MIN_ANGLES = np.array([60, 65, 65, 65, 65])
MAX_ANGLES = np.array([120, 115, 115, 115, 115])

MIN_HAND_DISTANCE_M = 0.150
TARGET_HAND_CLEARANCE_M = 0.200

POSITION_WEIGHT = 1.0
MOVEMENT_WEIGHT = 0.02


def calculate_target_position(hand, workspace):

    hand = np.asarray(hand, dtype=float)

    origin, normal, _, _, _ = workspace_geometry(
        workspace["corners_base_m"]
    )

    origin = np.asarray(origin)
    normal = orient_normal_toward_base(origin, normal)

    # The servo model places HOME almost on the table plane, so it cannot
    # reliably choose which side is above. Use the fixed base marker origin.
    hand_height = float(np.dot(hand - origin, normal))
    target_height = max(
        hand_height + TARGET_HAND_CLEARANCE_M,
        TARGET_HAND_CLEARANCE_M
    )
    target = hand + (target_height - hand_height) * normal

    return target


def orient_normal_toward_base(plane_origin, normal):
    """Orient the table normal toward marker 20 at the base origin."""
    normal = np.asarray(normal, dtype=float)
    normal /= np.linalg.norm(normal)
    vector_to_base = -np.asarray(plane_origin, dtype=float)
    if np.dot(vector_to_base, normal) < 0:
        normal = -normal
    return normal


def solve_hand_ik(hand, current_angles, workspace):

    hand = np.asarray(hand, dtype=float)

    current = np.asarray(
        current_angles[:5],
        dtype=float
    )

    target = calculate_target_position(
        hand, workspace
    )
   
    
    def residual(angles):

        full_angles = np.append(angles, 73)

        predicted = forward_kinematics(
            full_angles
        )

        position_error = (
            predicted - target
        ) * POSITION_WEIGHT

        # Prefer small joint changes.
        movement_error = (
            (angles - current) / 30.0
        ) * MOVEMENT_WEIGHT

        return np.concatenate([
            position_error,
            movement_error
        ])

    result = least_squares(
        residual,
        x0=np.clip(
            current,
            MIN_ANGLES,
            MAX_ANGLES
        ),
        bounds=(MIN_ANGLES, MAX_ANGLES),
        max_nfev=100
    )

    if not result.success:
        return None, {
            "reason": "IK optimization failed"
        }

    angles = np.round(result.x).astype(int)

    angles = angles.tolist() + [73]

    predicted = forward_kinematics(angles)

    error_mm = float(
        np.linalg.norm(predicted - target) * 1000
    )

    distance_mm = float(
        np.linalg.norm(predicted - hand) * 1000
    )

    predicted_height = height_above_workspace(
        predicted, workspace
    )

    print(
        "Hand height [mm]:",
        round(height_above_workspace(hand, workspace) * 1000, 1)
    )

    print(
        "Target height [mm]:",
        round(height_above_workspace(target, workspace) * 1000, 1)
    )

    print(
        "Predicted gripper height [mm]:",
        round(predicted_height * 1000, 1)
    )

    print("IK error [mm]:", round(error_mm, 1))
    print("Hand distance [mm]:", round(distance_mm, 1))
    print("Calculated angles:", angles)
    print("Workspace clearance [mm]:", round(predicted_height * 1000, 1))
    print("\n--- COORDINATE DEBUG ---")

    print("Hand [cm]:",
          np.round(hand * 100, 2))

    print("Target [cm]:",
          np.round(target * 100, 2))

    print("Predicted gripper [cm]:",
          np.round(predicted * 100, 2))

    print("Home position [cm]:",
          np.round(forward_kinematics(HOME) * 100, 2))

    print("Workspace corners [cm]:",
          np.round(
              np.asarray(workspace["corners_base_m"]) * 100,
              2
          ))
    
    status = {
        "target_position_m": target.tolist(),
        "predicted_position_m": predicted.tolist(),
        "position_error_mm": error_mm,
        "hand_distance_mm": distance_mm
    }

    status["workspace_clearance_mm"] = predicted_height * 1000

    if error_mm > 50:
        status["reason"] = (
            f"Target not reachable: IK error {error_mm:.0f} mm"
        )
        return None, status

    if predicted_height < MIN_HAND_DISTANCE_M:
        status["reason"] = (
            f"Gripper clearance {predicted_height * 1000:.0f} mm "
            "is below 150 mm"
        )
        return None, status

    if distance_mm < MIN_HAND_DISTANCE_M * 1000:
        status["reason"] = (
            f"Predicted hand gap {distance_mm:.0f} mm "
            "is below 150 mm"
        )
        return None, status

    status["reason"] = "OK"

    return angles, status


def height_above_workspace(point, workspace):

    origin, normal, _, _, _ = workspace_geometry(
        workspace["corners_base_m"]
    )

    origin = np.asarray(origin, dtype=float)
    normal = orient_normal_toward_base(origin, normal)

    return float(
        np.dot(np.asarray(point) - origin, normal)
    )
