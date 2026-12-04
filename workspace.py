"""Hand tracking footprint inside the yellow table border, in marker 20 coordinates."""

import json
from pathlib import Path

import numpy as np

from light_targeting import project_hand_to_surface


WORKSPACE_FILE = Path(__file__).with_name("workspace_base.json")


def workspace_geometry(corners):
    points = np.asarray(corners, dtype=float)
    if points.shape != (4, 3) or not np.all(np.isfinite(points)):
        raise ValueError("Workspace needs four finite XYZ corners")
    origin = points[0]
    u = points[1] - origin
    u_length = np.linalg.norm(u)
    normal = np.cross(points[1] - origin, points[3] - origin)
    normal_length = np.linalg.norm(normal)
    if u_length < 0.1 or normal_length < 0.01:
        raise ValueError("Workspace corners are too close or collinear")
    u /= u_length
    normal /= normal_length
    v = np.cross(normal, u)
    coordinates = np.column_stack(((points - origin) @ u, (points - origin) @ v))
    area = 0.5 * abs(np.dot(coordinates[:, 0], np.roll(coordinates[:, 1], -1))
                     - np.dot(coordinates[:, 1], np.roll(coordinates[:, 0], -1)))
    residual_mm = float(np.max(np.abs((points - origin) @ normal)) * 1000)
    if not np.isfinite(area) or area < 0.01 or residual_mm > 15:
        raise ValueError(f"Invalid workspace plane: area {area:.3f} m², residual {residual_mm:.1f} mm")
    return origin, normal, u, v, coordinates


def load_workspace(path=WORKSPACE_FILE):
    data = json.loads(Path(path).read_text())
    if data.get("coordinate_frame") != "base_marker_20":
        raise ValueError("Workspace must use base_marker_20 coordinates")
    workspace_geometry(data["corners_base_m"])
    return data


def project_hand_to_workspace(hand_base_m, workspace):
    """Return the hand's table projection and whether it is inside the border."""
    origin, normal, u, v, corners_2d = workspace_geometry(workspace["corners_base_m"])
    target = project_hand_to_surface(hand_base_m, origin, normal)
    point = np.array([np.dot(target - origin, u), np.dot(target - origin, v)])
    inside = False
    for i in range(4):
        a = corners_2d[i]
        b = corners_2d[(i + 1) % 4]
        if (a[1] > point[1]) != (b[1] > point[1]):
            crossing_x = a[0] + (point[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if point[0] < crossing_x:
                inside = not inside
    return target, inside
