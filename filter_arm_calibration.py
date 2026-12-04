import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent

INPUT = ROOT / "arm_marker_calibration.json"
OUTPUT = ROOT / "arm_marker_calibration_filtered.json"

MAX_STD_MM = 15.0

data = json.loads(INPUT.read_text())

for i, sample in enumerate(data["samples"]):

    poses = sample["world_poses"]

    for role in list(poses):

        # Keep base separately for further validation
        if role == "base":
            continue

        std_mm = (
            np.linalg.norm(poses[role]["std_m"])
            * 1000
        )

        if std_mm > MAX_STD_MM:

            print(
                f"Pose {i + 1}: "
                f"Removing {role} "
                f"({std_mm:.1f} mm)"
            )

            del poses[role]

OUTPUT.write_text(
    json.dumps(data, indent=2)
)

print(f"\nSaved: {OUTPUT}")