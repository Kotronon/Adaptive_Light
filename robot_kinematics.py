import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "arm_kinematics_v2.json"

data = json.loads(MODEL_FILE.read_text())
model = data["model"]
COORDINATE_FRAME = data.get("coordinate_frame")

POWERS = np.asarray(model["powers"])
COEFFICIENTS = np.asarray(model["coefficients"])
INTERCEPT = np.asarray(model["intercept"])

ANGLE_CENTER = model["angle_center"]
ANGLE_SCALE = model["angle_scale"]

ANGLE_MIN = np.asarray(data["angle_min"])
ANGLE_MAX = np.asarray(data["angle_max"])


def forward_kinematics(servo_angles):

    angles = np.asarray(
        servo_angles[:5],
        dtype=float
    )

    if angles.shape != (5,) or not np.all(np.isfinite(angles)):
        raise ValueError("Invalid servo angles")

    if np.any(angles < ANGLE_MIN):
        raise ValueError("Below calibrated angle range")

    if np.any(angles > ANGLE_MAX):
        raise ValueError("Above calibrated angle range")

    normalized = (
        angles - ANGLE_CENTER
    ) / ANGLE_SCALE

    features = np.prod(
        normalized[None, :] ** POWERS,
        axis=1
    )

    position = INTERCEPT + features @ COEFFICIENTS

    return position


if __name__ == "__main__":

    angles = [90, 90, 90, 90, 90, 73]

    position = forward_kinematics(angles)

    print("Servo angles:", angles)
    print(f"Position in {COORDINATE_FRAME} [m]:", position)
    print(f"Position in {COORDINATE_FRAME} [cm]:", position * 100)
