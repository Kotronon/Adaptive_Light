import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

FILE = Path(__file__).with_name(
    "arm_marker_calibration_mixed.json"
)

data = json.loads(FILE.read_text())
samples = data["samples"]

roles = ["base", "wrist", "gripper_light"]

points = {role: [] for role in roles}

for sample in samples:
    poses = sample["world_poses"]

    for role in roles:
        if role in poses:
            points[role].append(
                poses[role]["position_m"]
            )

print(f"Calibration samples: {len(samples)}")

for role in roles:
    points[role] = np.asarray(points[role])

    if len(points[role]) == 0:
        print(f"{role}: no measurements")
        continue

    print(f"\n{role}")
    print(f"Measurements: {len(points[role])}")
    print("Mean [m]:", points[role].mean(axis=0))
    print("Std [mm]:", points[role].std(axis=0) * 1000)

# Check base marker stability
if len(points["base"]):
    base_center = points["base"].mean(axis=0)

    deviations = np.linalg.norm(
        points["base"] - base_center,
        axis=1
    )

    print("\nBase marker stability")
    print("Mean deviation [mm]:", deviations.mean() * 1000)
    print("Max deviation [mm]:", deviations.max() * 1000)
print("\n--- Pose overview ---")

for i, sample in enumerate(samples):

    poses = sample["world_poses"]
    angles = sample["servo_angles"]

    print(f"\nPose {i + 1}")
    print("Angles:", angles)

    for role, pose in poses.items():

        position = np.array(pose["position_m"])

        std = np.array(
            pose.get("std_m", [np.nan] * 3)
        )

        print(
            f"{role:15s} "
            f"Position [m]: {position.round(4)} | "
            f"Std [mm]: {(std * 1000).round(2)}"
        )

    if "wrist" in poses and "gripper_light" in poses:

        wrist = np.array(
            poses["wrist"]["position_m"]
        )

        gripper = np.array(
            poses["gripper_light"]["position_m"]
        )

        distance = np.linalg.norm(wrist - gripper)

        print(
            f"Wrist-Gripper distance: "
            f"{distance * 100:.2f} cm"
        )
        
# Visualization
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

colors = {
    "base": "black",
    "wrist": "blue",
    "gripper_light": "orange"
}

for role in roles:
    p = points[role]

    if len(p):
        ax.scatter(
            p[:, 0],
            p[:, 1],
            p[:, 2],
            color=colors[role],
            label=role,
            s=50
        )

for sample in samples:
    poses = sample["world_poses"]

    if all(role in poses for role in roles):
        chain = np.array([
            poses[role]["position_m"]
            for role in roles
        ])

        ax.plot(
            chain[:, 0],
            chain[:, 1],
            chain[:, 2],
            color="gray",
            alpha=0.3
        )

ax.set_xlabel("X [m]")
ax.set_ylabel("Y [m]")
ax.set_zlabel("Z [m]")
ax.set_title("Robot arm calibration")
ax.set_aspect("equal")
ax.legend()

plt.tight_layout()
plt.show()