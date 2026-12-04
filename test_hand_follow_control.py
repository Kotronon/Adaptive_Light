import unittest

import numpy as np

from test_hand_follow_steps import choose_pose, rate_limit_angles, smooth_position


class HandFollowControlTests(unittest.TestCase):
    def test_filter_uses_time_constant(self):
        result = smooth_position([1, 0, 0], [0, 0, 0], 0.12, 0.12)
        self.assertTrue(np.allclose(result, [1 - np.exp(-1), 0, 0]))

    def test_filter_is_independent_of_frame_partition(self):
        one_step = smooth_position([1, 0, 0], [0, 0, 0], 0.12, 0.12)
        split_steps = [0.0, 0.0, 0.0]
        for _ in range(4):
            split_steps = smooth_position([1, 0, 0], split_steps, 0.03, 0.12)
        self.assertTrue(np.allclose(one_step, split_steps))

    def test_filter_does_not_change_position_for_zero_elapsed_time(self):
        previous = np.array([0.2, -0.1, 0.4])
        result = smooth_position([1, 0, 0], previous, 0, 0.12)
        self.assertTrue(np.array_equal(result, previous))

    def test_joint_targets_are_rate_limited(self):
        result = rate_limit_angles(
            [90, 110, 110, 110, 90, 73],
            [90, 90, 90, 90, 90, 73],
            0.12,
            18,
        )
        self.assertEqual(result, [90, 92, 92, 92, 90, 73])

    def test_joint_deadband_suppresses_small_changes(self):
        current = [90, 92, 92, 92, 90, 73]
        result = rate_limit_angles(
            [90, 91, 93, 92, 90, 73], current, 0.12, 18
        )
        self.assertEqual(result, current)

    def test_pose_selection_uses_a_calibrated_pose_in_distance_range(self):
        candidates = [
            (1, [90, 90, 90, 90, 90, 73], np.array([0.30, 0.0, 0.0])),
            (2, [100, 100, 90, 80, 90, 73], np.array([0.20, 0.0, 0.0])),
        ]
        result = choose_pose(
            np.zeros(3), [90, 90, 90, 90, 90, 73], candidates,
            150, 500, float("inf"),
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["pose_index"], 2)
        self.assertEqual(result["predicted_hand_distance_mm"], 200)

    def test_pose_selection_rejects_when_no_calibrated_pose_is_in_range(self):
        candidates = [
            (1, [90, 90, 90, 90, 90, 73], np.array([0.60, 0.0, 0.0])),
        ]
        result = choose_pose(
            np.zeros(3), [90, 90, 90, 90, 90, 73], candidates,
            150, 500, float("inf"),
        )
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()