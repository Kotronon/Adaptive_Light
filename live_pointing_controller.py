
"""
Live pointing controller interface.

Requires measured hand position and measured marker pose.
Produces joint proposals for preview.
Does not execute hardware commands.
"""

import time

import numpy as np

from marker_base_frame import point_in_base_frame
from visual_servoing import PointingController

from workspace import (
    load_workspace,
    project_hand_to_workspace
)


MAX_MEASUREMENT_AGE_S = 0.25
MAX_SYNC_DIFFERENCE_S = 0.10

MIN_UPDATE_INTERVAL_S = 0.25

SMOOTHING_TIME_S = 0.2
MIN_TRACKING_DURATION_S = 0.5


class LivePointingController:

    def __init__(self):

        self.controller = PointingController()

        self.workspace = load_workspace()

        self.smoothed_hand = None

        self.last_hand_time = None
        self.last_update = None
        self.tracking_since = None

    def reset_tracking(self):

        self.smoothed_hand = None
        self.last_hand_time = None
        self.tracking_since = None

    def blocked(self, reason):

        self.reset_tracking()

        return None, {
            "valid": False,
            "reason": reason
        }

    def smooth_hand(self, hand, now):

        if (
            self.smoothed_hand is None
            or self.last_hand_time is None
        ):

            self.smoothed_hand = hand.copy()

        else:

            dt = max(
                0.0,
                now - self.last_hand_time
            )

            alpha = 1.0 - np.exp(
                -dt / SMOOTHING_TIME_S
            )

            self.smoothed_hand = (
                alpha * hand
                + (1.0 - alpha)
                * self.smoothed_hand
            )

        self.last_hand_time = now

        return self.smoothed_hand

    def update(
        self,
        hand_board,
        marker_pose_board,
        current_angles,
        hand_timestamp,
        marker_timestamp
    ):

        now = time.monotonic()

        if hand_board is None:

            return self.blocked(
                "HAND LOST"
            )

        if marker_pose_board is None:

            return self.blocked(
                "MARKER 22 LOST"
            )

        if (
            hand_timestamp is None
            or marker_timestamp is None
        ):
            return self.blocked(
                "MISSING TIMESTAMPS"
            )

        ages = np.asarray([
            now - hand_timestamp,
            now - marker_timestamp
        ])

        if (
            not np.all(np.isfinite(ages))
            or np.any(ages < 0)
            or np.any(
                ages > MAX_MEASUREMENT_AGE_S
            )
        ):
            return self.blocked(
                "STALE MEASUREMENT"
            )

        if (
            abs(hand_timestamp - marker_timestamp)
            > MAX_SYNC_DIFFERENCE_S
        ):
            return self.blocked(
                "MEASUREMENTS NOT SYNCHRONIZED"
            )

        # Both measurements must use the current
        # ChArUco board coordinate system.
        base_reference = self.workspace[
            "base_reference_board_frame"
        ]

        hand_base = point_in_base_frame(
            hand_board,
            base_reference
        )

        marker_position_board = (
            marker_pose_board.get(
                "position",
                marker_pose_board.get("position_m")
            )
        )

        marker_position_base = point_in_base_frame(
            marker_position_board,
            base_reference
        )

        marker_rotation_base = (
            np.asarray(
                base_reference["rotation"]
            ).T
            @ np.asarray(
                marker_pose_board["rotation"]
            )
        )

        if not np.all(np.isfinite(hand_base)):

            return self.blocked(
                "INVALID HAND POSITION"
            )

        _, inside = project_hand_to_workspace(
            hand_base,
            self.workspace
        )

        if not inside:

            return self.blocked(
                "HAND OUTSIDE WORKSPACE"
            )

        smoothed_hand = self.smooth_hand(
            hand_base, now
        )

        if self.tracking_since is None:

            self.tracking_since = now

        if (
            now - self.tracking_since
            < MIN_TRACKING_DURATION_S
        ):

            return None, {
                "valid": False,
                "reason": "TRACKING STABILIZING"
            }

        if (
            self.last_update is not None
            and now - self.last_update
            < MIN_UPDATE_INTERVAL_S
        ):

            return None, {
                "valid": False,
                "reason": "WAITING FOR UPDATE"
            }

        self.last_update = now

        next_angles, status = (
            self.controller.calculate_step(
                hand_position=smoothed_hand,

                marker_position=marker_position_base,

                marker_rotation=marker_rotation_base,

                current_angles=current_angles
            )
        )

        status["hand_base_m"] = (
            smoothed_hand.tolist()
        )

        status["preview_only"] = True

        return next_angles, status
