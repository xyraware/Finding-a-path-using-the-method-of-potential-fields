import unittest

import numpy as np
from simple_movement import PotentialFieldRobot


class NavigationTests(unittest.TestCase):
    def robot(self, **kwargs):
        options = dict(width=10, height=10, start=(0, 0),
                       goal=(2, 0), obstacles=[], step_size=0.1)
        options.update(kwargs)
        return PotentialFieldRobot(**options)

    def test_attraction(self):
        np.testing.assert_allclose(self.robot().compute_attractive_force(), [2, 0])

    def test_repulsion(self):
        robot = self.robot(obstacles=[(1, 0)], k_rep=3, influence_radius=1.5)
        np.testing.assert_allclose(robot.compute_repulsive_force(), [-1, 0])

    def test_step_moves_towards_goal(self):
        robot = self.robot()
        self.assertEqual(robot.step(), "moved")
        np.testing.assert_allclose(robot.current_pos, [0.1, 0])
        self.assertEqual(len(robot.path), 2)

    def test_goal_threshold(self):
        robot = self.robot(goal=(0.05, 0))
        self.assertEqual(robot.step(), "goal")
        np.testing.assert_allclose(robot.path[-1], robot.goal)

    def test_balanced_forces(self):
        robot = self.robot(goal=(1, 0), obstacles=[(1, 0)],
                           k_rep=2, influence_radius=2)
        self.assertEqual(robot.step(), "stuck")
        np.testing.assert_allclose(robot.current_pos, [0, 0])

    def test_goal_state_matches_path(self):
        robot = self.robot(goal=(0.05, 0))
        self.assertEqual(robot.step(), "goal")
        np.testing.assert_array_equal(robot.current_pos, robot.path[-1])
        robot.step()
        self.assertEqual(len(robot.path), 2)

    def test_outside_influence(self):
        robot = self.robot(obstacles=[(3, 0)])
        np.testing.assert_array_equal(robot.compute_repulsive_force(), [0, 0])
