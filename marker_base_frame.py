"""Convert board-frame marker positions into fixed base marker 20 coordinates."""

import numpy as np


def point_in_base_frame(point_world, base_pose):
    point = np.asarray(point_world, dtype=float)
    origin = np.asarray(
        base_pose.get("position", base_pose.get("position_m")), dtype=float
    )
    rotation = np.asarray(base_pose["rotation"], dtype=float)

    if point.shape != (3,) or origin.shape != (3,) or rotation.shape != (3, 3):
        raise ValueError("Invalid base marker pose")
    if not (np.all(np.isfinite(point)) and np.all(np.isfinite(origin))
            and np.all(np.isfinite(rotation))):
        raise ValueError("Non-finite base marker pose")

    return rotation.T @ (point - origin)
