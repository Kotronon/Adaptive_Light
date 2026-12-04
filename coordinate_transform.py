import json
import numpy as np

from pathlib import Path

FILE = Path(__file__).with_name(
    "arm_marker_calibration.json"
)


def load_robot_transform():
    data = json.loads(FILE.read_text())

    base_poses = [
        sample["world_poses"]["base"]
        for sample in data["samples"]
        if "base" in sample["world_poses"]
    ]

    if not base_poses:
        raise RuntimeError("Base marker missing")

    t = np.mean([
        pose["position_m"]
        for pose in base_poses
    ], axis=0)

    R_mean = np.mean([
        pose["rotation"]
        for pose in base_poses
    ], axis=0)

    U, _, Vt = np.linalg.svd(R_mean)

    correction = np.eye(3)
    correction[2, 2] = np.linalg.det(U @ Vt)

    R = U @ correction @ Vt

    T_world_robot = np.eye(4)

    T_world_robot[:3, :3] = R
    T_world_robot[:3, 3] = t

    return np.linalg.inv(T_world_robot)


T_ROBOT_WORLD = load_robot_transform()


def world_to_robot(point_world):
    point = np.append(point_world, 1.0)

    return (T_ROBOT_WORLD @ point)[:3]


def robot_to_world(point_robot):
    point = np.append(point_robot, 1.0)

    return (
        np.linalg.inv(T_ROBOT_WORLD) @ point
    )[:3]


if __name__ == "__main__":
    print("World to robot:")
    print(T_ROBOT_WORLD)

    base_world = np.linalg.inv(
        T_ROBOT_WORLD
    )[:3, 3]

    print("Base in world:", base_world)
    print("Base in robot:", world_to_robot(base_world))