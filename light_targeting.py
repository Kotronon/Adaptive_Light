import numpy as np


def project_hand_to_surface(hand_position, surface_point, surface_normal):
    """Project a tracked hand onto the work surface in base marker 20 coordinates."""
    hand = np.asarray(hand_position, dtype=float)
    point = np.asarray(surface_point, dtype=float)
    normal = np.asarray(surface_normal, dtype=float)
    if any(v.shape != (3,) or not np.all(np.isfinite(v)) for v in (hand, point, normal)):
        raise ValueError("Expected finite XYZ positions and surface normal")
    length = np.linalg.norm(normal)
    if length < 1e-9:
        raise ValueError("Surface normal must be nonzero")
    normal = normal / length
    return hand - normal * np.dot(hand - point, normal)


def calculate_light_direction(target_position, light_position):
    """Target and light must use the same frame (base_marker_20 for Braccio)."""
    target_position = np.asarray(target_position, dtype=float)
    light_position = np.asarray(light_position, dtype=float)

    direction = target_position - light_position
    distance = np.linalg.norm(direction)

    if distance < 1e-6:
        raise ValueError("Invalid target position")

    return direction / distance


def calculate_light_angles(direction):
    x, y, z = direction

    yaw = np.arctan2(y, x)
    pitch = np.arctan2(z, np.hypot(x, y))

    return np.degrees([yaw, pitch])
