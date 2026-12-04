
"""
Offline pointing controller test.

Uses V3 as a simulated robot.
No serial connection or motor movement.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from robot_pose_v3 import forward_pose
from visual_servoing import PointingController
from workspace import load_workspace


ROOT = Path(__file__).resolve().parent

OUTPUT = ROOT / "pointing_test_results.json"
PLOT = ROOT / "pointing_test_errors.png"

HOME = [90, 90, 90, 90, 90, 73]

MAX_ITERATIONS = 30


def make_test_targets(workspace):

    corners = np.asarray(
        workspace["corners_base_m"]
    )

    center = corners.mean(axis=0)

    targets = {
        "center": center
    }

    # Interior targets, not the exact corners.
    for i, corner in enumerate(corners):

        targets[f"area_{i + 1}"] = (
            center + 0.6 * (corner - center)
        )

    return targets


def test_target(name, target, controller):

    angles = HOME.copy()

    history = []

    for iteration in range(MAX_ITERATIONS):

        position, rotation = forward_pose(angles)

        next_angles, status = (
            controller.calculate_step(
                hand_position=target,
                marker_position=position,
                marker_rotation=rotation,
                current_angles=angles
            )
        )

        history.append({
            "iteration": iteration,

            "servo_angles": angles.copy(),

            "position_m": position.tolist(),

            **status
        })

        error = status.get(
            "angular_error_deg", float("nan")
        )

        print(
            f"{name} | "
            f"Step {iteration:02d} | "
            f"Error {error:.2f} deg | "
            f"{status['reason']}"
        )

        if next_angles is None:
            break

        if status["reason"] == "ALIGNED":
            break

        if next_angles == angles:
            break

        angles = next_angles

    return {
        "target_name": name,
        "target_position_m": target.tolist(),
        "final_angles": angles,
        "history": history
    }


def plot_results(results):

    fig, ax = plt.subplots(figsize=(10, 5))

    for result in results:

        errors = [
            step.get("angular_error_deg", np.nan)
            for step in result["history"]
        ]

        ax.plot(
            errors,
            marker="o",
            label=result["target_name"]
        )

    ax.axhline(
        3,
        linestyle="--",
        label="3 degree reference"
    )

    ax.set_xlabel("Controller iteration")

    ax.set_ylabel("Angular error [deg]")

    ax.set_title(
        "Simulated pointing controller test"
    )

    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(PLOT, dpi=200)

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        nargs=3,
        type=float,
        help="Target XYZ in base coordinates [m]"
    )

    args = parser.parse_args()

    workspace = load_workspace()

    controller = PointingController()

    if args.target is not None:

        targets = {
            "custom": np.asarray(args.target)
        }

    else:

        targets = make_test_targets(workspace)

    results = []

    for name, target in targets.items():

        print("\nTesting:", name)

        results.append(
            test_target(
                name,
                target,
                controller
            )
        )

    report = {
        "simulation_only": True,

        "coordinate_frame": "base_marker_20",

        "inverse_kinematics_safe": False,

        "results": results
    }

    OUTPUT.write_text(
        json.dumps(report, indent=2)
    )

    plot_results(results)

    print("\nSaved:", OUTPUT)
    print("Saved:", PLOT)


if __name__ == "__main__":
    main()
