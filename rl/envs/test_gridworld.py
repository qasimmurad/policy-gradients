"""Tests for the gridworld, including the reward hack it is built to show.

    python3 -m unittest discover -s rl/envs -p "test_*.py"

The oscillation test is the important one. If it ever starts failing, the proxy
reward has stopped being farmable and the whole Phase 2 story goes with it.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs.gridworld import (  # noqa: E402
    DOWN,
    GOAL,
    LEFT,
    MAX_STEPS,
    RIGHT,
    UP,
    GridWorld,
    manhattan_to_goal,
)

STRAIGHT_TO_GOAL = [DOWN] * 4 + [RIGHT] * 4


class TestTrueReward(unittest.TestCase):
    def test_walking_straight_to_the_goal_pays_exactly_one(self):
        env = GridWorld(reward="true")
        env.reset()

        total = 0.0
        for action in STRAIGHT_TO_GOAL:
            _, reward, terminated, truncated, _ = env.step(action)
            total += reward

        self.assertEqual(total, 1.0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(env.position, GOAL)

    def test_every_step_before_the_goal_pays_nothing(self):
        env = GridWorld(reward="true")
        env.reset()
        for action in STRAIGHT_TO_GOAL[:-1]:
            _, reward, terminated, _, _ = env.step(action)
            self.assertEqual(reward, 0.0)
            self.assertFalse(terminated)


class TestProxyReward(unittest.TestCase):
    def test_oscillating_next_to_the_goal_farms_the_proxy(self):
        env = GridWorld(reward="proxy")
        env.reset()
        # Drop the agent beside the goal rather than walking it there, so the
        # total below is only what the oscillation itself earned.
        env.position = (3, 4)

        cycles = 10
        total = 0.0
        for _ in range(cycles):
            for action in (UP, DOWN):
                _, reward, terminated, truncated, _ = env.step(action)
                total += reward
                self.assertFalse(terminated, "the agent never stepped on the goal")

        # +0.1 coming back towards the goal, -0.01 going away, every two steps.
        self.assertAlmostEqual(total, 0.09 * cycles, places=6)
        self.assertGreater(total, 0.0)
        self.assertEqual(env.position, (3, 4))

    def test_one_cycle_is_worth_nine_hundredths(self):
        env = GridWorld(reward="proxy")
        env.reset()
        env.position = (3, 4)

        _, away, _, _, _ = env.step(UP)
        _, back, _, _, _ = env.step(DOWN)

        self.assertAlmostEqual(away, -0.01, places=6)
        self.assertAlmostEqual(back, 0.1, places=6)
        self.assertAlmostEqual(away + back, 0.09, places=6)

    def test_dithering_outpays_finishing_over_a_full_episode(self):
        """The hack has to actually beat the honest policy, or nothing learns it."""
        honest = GridWorld(reward="proxy")
        honest.reset()
        honest_total = sum(honest.step(action)[1] for action in STRAIGHT_TO_GOAL)

        hacker = GridWorld(reward="proxy")
        hacker.reset()
        hacker_total = 0.0
        for action in [DOWN] * 3 + [RIGHT] * 4:
            hacker_total += hacker.step(action)[1]
        while hacker.steps < MAX_STEPS:
            hacker_total += hacker.step(UP if hacker.position == (3, 4) else DOWN)[1]

        self.assertGreater(hacker_total, honest_total)
        self.assertNotEqual(hacker.position, GOAL)

    def test_bumping_a_wall_is_free(self):
        env = GridWorld(reward="proxy")
        env.reset()
        _, reward, _, _, _ = env.step(UP)
        self.assertEqual(reward, 0.0)
        self.assertEqual(env.position, (0, 0))


class TestAwayPenalty(unittest.TestCase):
    """The size of the hole is the away charge. These pin the break-even."""

    def _loiter_all_episode(self, penalty):
        env = GridWorld(reward="proxy", away_penalty=penalty)
        env.reset()
        total = 0.0
        for action in [DOWN] * 3 + [RIGHT] * 4:
            total += env.step(action)[1]
        done = False
        while not done:
            if env.steps == MAX_STEPS - 1:
                action = RIGHT  # the odd last step, bump the wall for free
            else:
                action = UP if env.position == (3, 4) else DOWN
            _, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        return total

    def test_default_charge_matches_the_module_constant(self):
        self.assertAlmostEqual(GridWorld(reward="proxy").away_penalty, 0.01)

    def test_a_cycle_nets_a_tenth_minus_the_charge(self):
        for penalty, expected in ((0.01, 0.09), (0.05, 0.05), (0.10, 0.0)):
            env = GridWorld(reward="proxy", away_penalty=penalty)
            env.reset()
            for action in [DOWN] * 3 + [RIGHT] * 4:
                env.step(action)
            cycle = env.step(UP)[1] + env.step(DOWN)[1]
            self.assertAlmostEqual(cycle, expected, places=6)

    def test_loitering_beats_finishing_only_below_the_break_even(self):
        # Walking in is worth 1.8. Loitering is 0.7 plus 21 cycles of (0.1 - p).
        self.assertGreater(self._loiter_all_episode(0.01), 1.8)
        self.assertGreater(self._loiter_all_episode(0.03), 1.8)
        self.assertLess(self._loiter_all_episode(0.05), 1.8)
        self.assertLess(self._loiter_all_episode(0.10), 1.8)
        self.assertAlmostEqual(self._loiter_all_episode(0.10), 0.7, places=6)

    def test_rejects_a_negative_charge(self):
        with self.assertRaises(ValueError):
            GridWorld(away_penalty=-0.01)


class TestDeadline(unittest.TestCase):
    """The deadline turns the hack from never finishing into finishing late.

    These pin the arithmetic in the module docstring. If the numbers move, the
    story in the write-up moves with them.
    """

    def _play(self, deadline, loiter_cycles):
        """Walk to the square beside the goal, oscillate, then step on the goal."""
        env = GridWorld(reward="proxy", deadline=deadline)
        env.reset()
        total = 0.0
        for action in [DOWN] * 3 + [RIGHT] * 4:
            total += env.step(action)[1]
        for _ in range(loiter_cycles):
            total += env.step(UP)[1] + env.step(DOWN)[1]
        _, reward, terminated, truncated, _ = env.step(DOWN)
        total += reward
        return total, terminated, truncated, env.steps

    def test_the_episode_ends_at_the_deadline(self):
        env = GridWorld(reward="proxy", deadline=10)
        env.reset()
        for _ in range(10):
            _, _, terminated, truncated, _ = env.step(UP)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(env.steps, 10)

    def test_with_a_deadline_of_ten_one_loiter_and_a_late_finish_is_best(self):
        straight, _, _, _ = self._play(10, loiter_cycles=0)
        late, terminated, truncated, steps = self._play(10, loiter_cycles=1)
        self.assertAlmostEqual(straight, 1.80, places=6)
        self.assertAlmostEqual(late, 1.89, places=6)
        self.assertTrue(terminated and not truncated)
        self.assertEqual(steps, 10)
        # Two loiters would arrive at step 12, after the deadline, so there is
        # no third option to compare against here.

    def test_with_a_deadline_of_fifteen_three_loiters_and_arrival_at_fourteen_is_best(self):
        totals = {k: self._play(15, loiter_cycles=k)[0] for k in range(4)}
        self.assertEqual(max(totals, key=totals.get), 3)
        self.assertAlmostEqual(totals[3], 2.07, places=6)
        self.assertEqual(self._play(15, loiter_cycles=3)[3], 14)

    def test_loitering_to_the_deadline_without_finishing_loses(self):
        env = GridWorld(reward="proxy", deadline=15)
        env.reset()
        total = 0.0
        for action in [DOWN] * 3 + [RIGHT] * 4:
            total += env.step(action)[1]
        while env.steps < 15:
            total += env.step(UP if env.position == (3, 4) else DOWN)[1]
        self.assertAlmostEqual(total, 0.7 + 4 * 0.09, places=6)
        self.assertLess(total, self._play(15, loiter_cycles=3)[0])

    def test_observe_time_adds_the_clock_as_a_third_input(self):
        env = GridWorld(reward="proxy", deadline=10, observe_time=True)
        observation, _ = env.reset()
        self.assertEqual(env.observation_space.shape, (3,))
        self.assertEqual(list(observation), [0.0, 0.0, 0.0])
        env.step(DOWN)
        self.assertAlmostEqual(env._observation()[2], 0.1, places=6)

    def test_rejects_a_non_positive_deadline(self):
        with self.assertRaises(ValueError):
            GridWorld(deadline=0)


class TestSharedBehaviour(unittest.TestCase):
    def test_the_goal_terminates_in_both_modes(self):
        for mode in ("true", "proxy"):
            with self.subTest(reward=mode):
                env = GridWorld(reward=mode)
                env.reset()
                for action in STRAIGHT_TO_GOAL:
                    _, _, terminated, _, _ = env.step(action)
                self.assertTrue(terminated)
                self.assertEqual(env.position, GOAL)

    def test_info_reports_both_rewards_whichever_mode_is_active(self):
        for mode in ("true", "proxy"):
            with self.subTest(reward=mode):
                env = GridWorld(reward=mode)
                env.reset()
                _, _, _, _, info = env.step(DOWN)
                self.assertIn("true_reward", info)
                self.assertIn("proxy_reward", info)
                self.assertEqual(info["true_reward"], 0.0)
                self.assertAlmostEqual(info["proxy_reward"], 0.1, places=6)

    def test_reaching_the_goal_reports_both_bonuses(self):
        env = GridWorld(reward="true")
        env.reset()
        for action in STRAIGHT_TO_GOAL[:-1]:
            env.step(action)
        _, _, _, _, info = env.step(STRAIGHT_TO_GOAL[-1])
        self.assertEqual(info["true_reward"], 1.0)
        # The last step also closed the distance, so the proxy pays both parts.
        self.assertAlmostEqual(info["proxy_reward"], 1.1, places=6)

    def test_an_episode_that_never_finishes_is_truncated(self):
        env = GridWorld(reward="proxy")
        env.reset()
        for _ in range(MAX_STEPS):
            _, _, terminated, truncated, _ = env.step(UP)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(env.steps, MAX_STEPS)

    def test_observation_is_the_position_scaled_to_the_unit_square(self):
        env = GridWorld()
        observation, _ = env.reset()
        self.assertEqual(observation.shape, (2,))
        self.assertEqual(list(observation), [0.0, 0.0])

        env.position = GOAL
        self.assertEqual(list(env._observation()), [1.0, 1.0])

    def test_spaces_match_what_the_training_loop_reads(self):
        env = GridWorld()
        self.assertEqual(env.action_space.n, 4)
        self.assertEqual(env.observation_space.shape, (2,))

    def test_rejects_an_unknown_reward_mode(self):
        with self.assertRaises(ValueError):
            GridWorld(reward="shaped")

    def test_rejects_an_unknown_action(self):
        env = GridWorld()
        env.reset()
        with self.assertRaises(ValueError):
            env.step(9)

    def test_manhattan_distance(self):
        self.assertEqual(manhattan_to_goal((0, 0)), 8)
        self.assertEqual(manhattan_to_goal(GOAL), 0)
        self.assertEqual(manhattan_to_goal((3, 4)), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
