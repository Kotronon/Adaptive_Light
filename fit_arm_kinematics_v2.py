import json
import hashlib
import numpy as np

from pathlib import Path
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from marker_base_frame import point_in_base_frame


ROOT = Path(__file__).resolve().parent

INPUT = ROOT / "arm_marker_calibration_mixed.json"
OUTPUT = ROOT / "arm_kinematics_v2.json"

MAX_STD_MM = 30.0
ALPHA = 0.1
EXCLUDED_POSE_INDICES = {30}  # Marker 22 is not reliably visible here.


def load_samples():
    data = json.loads(INPUT.read_text())

    angles = []
    positions = []
    indices = []

    for sample in data["samples"]:
        if sample["pose_index"] in EXCLUDED_POSE_INDICES:
            print(f"Skipping pose {sample['pose_index']}: unreliable marker view")
            continue

        pose = sample["world_poses"].get("gripper_light")
        base_pose = sample["world_poses"].get("base")

        if pose is None:
            continue
        if base_pose is None:
            raise ValueError(f"Pose {sample['pose_index']} has no base marker 20")

        std_mm = np.linalg.norm(pose["std_m"]) * 1000

        if std_mm > MAX_STD_MM:
            print(
                f"Skipping pose {sample['pose_index']}: "
                f"std = {std_mm:.2f} mm"
            )
            continue

        angles.append(sample["servo_angles"][:5])
        positions.append(point_in_base_frame(pose["position_m"], base_pose))
        indices.append(sample["pose_index"])

    return (
        np.asarray(angles, dtype=float),
        np.asarray(positions, dtype=float),
        np.asarray(indices)
    )


def main():

    angles, positions, indices = load_samples()

    # Normalize servo angles
    normalized = (angles - 90.0) / 30.0

    # Linear, quadratic and interaction terms
    poly = PolynomialFeatures(
        degree=2,
        include_bias=False
    )

    X = poly.fit_transform(normalized)

    # Identical configurations belong to the same group
    _, groups = np.unique(
        angles,
        axis=0,
        return_inverse=True
    )

    groups = groups.ravel()

    predictions = np.zeros_like(positions)

    cv = LeaveOneGroupOut()

    for train, test in cv.split(X, positions, groups):

        model = Ridge(alpha=ALPHA)

        model.fit(X[train], positions[train])

        predictions[test] = model.predict(X[test])

    errors = np.linalg.norm(
        predictions - positions,
        axis=1
    ) * 1000

    metrics = {
        "mean_error_mm": float(errors.mean()),
        "median_error_mm": float(np.median(errors)),
        "rmse_mm": float(np.sqrt(np.mean(errors**2))),
        "p90_error_mm": float(np.percentile(errors, 90)),
        "max_error_mm": float(errors.max())
    }

    print("\nValidation results:")
    print(json.dumps(metrics, indent=2))

    # Train final model
    model = Ridge(alpha=ALPHA)
    model.fit(X, positions)

    result = {
        "sample_count": len(angles),
        "input": INPUT.name,
        "input_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
        "coordinate_frame": "base_marker_20",
        "target_marker_id": 22,
        "excluded_pose_indices": sorted(EXCLUDED_POSE_INDICES),
        "unvalidated_pose_indices": sorted(EXCLUDED_POSE_INDICES),

        "model": {
            "type": "polynomial_ridge",
            "degree": 2,
            "alpha": ALPHA,
            "angle_center": 90.0,
            "angle_scale": 30.0,
            "powers": poly.powers_.tolist(),
            "coefficients": model.coef_.T.tolist(),
            "intercept": model.intercept_.tolist()
        },

        "angle_min": angles.min(axis=0).tolist(),
        "angle_max": angles.max(axis=0).tolist(),

        "validation": metrics,

        # Do not enable automatic robot movement yet
        "inverse_kinematics_safe": False,

        "per_pose_errors": [
            {
                "pose_index": int(index),
                "error_mm": float(error)
            }
            for index, error in zip(indices, errors)
        ]
    }

    OUTPUT.write_text(json.dumps(result, indent=2))

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
