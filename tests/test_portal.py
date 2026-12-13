"""Unit tests for portal polygon geometry and smoothing (no camera needed)."""

import unittest

from src.portal import (
    OneEuroFilter,
    Portal,
    PortalSmoother,
    match_order,
    order_points,
)


class PortalTests(unittest.TestCase):
    def test_two_points_make_rectangle(self):
        portal = Portal.from_points([(300, 200), (100, 50)], 640, 480, min_size=10)
        self.assertEqual(portal.bbox, (100, 50, 201, 151))
        self.assertTrue(portal.is_axis_aligned_rectangle)
        self.assertEqual(len(portal.points), 4)

    def test_clamps_to_frame(self):
        portal = Portal.from_points([(-50, -50), (100, 100)], 640, 480, min_size=10)
        self.assertEqual(portal.bbox, (0, 0, 101, 101))

    def test_enforces_minimum_size(self):
        portal = Portal.from_points([(100, 100), (105, 105)], 640, 480, min_size=40)
        _, _, width, height = portal.bbox
        self.assertGreaterEqual(width, 40)
        self.assertGreaterEqual(height, 40)

    def test_min_size_larger_than_frame(self):
        portal = Portal.from_points([(1, 1), (2, 2)], 20, 10, min_size=100)
        self.assertEqual(portal.bbox, (0, 0, 20, 10))

    def test_four_points_form_ordered_polygon(self):
        points = [(100, 200), (300, 100), (600, 300), (500, 50)]
        portal = Portal.from_points(points, 640, 480, min_size=10)
        self.assertEqual(len(portal.points), 4)
        self.assertEqual(set(portal.points), set(points))
        self.assertEqual(portal.bbox, (100, 50, 501, 251))
        self.assertFalse(portal.is_axis_aligned_rectangle)

    def test_order_points_keeps_all_points(self):
        points = [(10, 10), (0, 0), (10, 0), (0, 10)]
        ordered = order_points(points)
        self.assertEqual(set(ordered), set(points))
        self.assertEqual(len(ordered), 4)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            Portal.from_points([], 640, 480)

    def test_needs_three_points(self):
        with self.assertRaises(ValueError):
            Portal(((0, 0), (10, 10)))


class MatchOrderTests(unittest.TestCase):
    def test_rotation_matches_previous(self):
        points = [(10, 0), (0, 10), (-10, 0), (0, -10)]
        previous = [(0, 10), (-10, 0), (0, -10), (10, 0)]
        self.assertEqual(match_order(points, previous), previous)

    def test_reversed_winding_matches_previous(self):
        points = [(10, 0), (0, 10), (-10, 0), (0, -10)]
        previous = list(reversed(points))
        self.assertEqual(match_order(points, previous), previous)

    def test_length_mismatch_returns_input(self):
        points = [(10, 0), (0, 10), (-10, 0), (0, -10)]
        self.assertEqual(match_order(points, [(1, 1)]), points)


class OneEuroFilterTests(unittest.TestCase):
    def test_first_value_passes_through(self):
        self.assertEqual(OneEuroFilter().filter(10.0, 0.0), 10.0)

    def test_invalid_cutoff(self):
        with self.assertRaises(ValueError):
            OneEuroFilter(min_cutoff=0.0)

    def test_converges_toward_constant_input(self):
        one_euro = OneEuroFilter(min_cutoff=1.0)
        timestamp = 0.0
        one_euro.filter(0.0, timestamp)
        value = 0.0
        for _ in range(50):
            timestamp += 0.033
            value = one_euro.filter(100.0, timestamp)
        self.assertGreater(value, 90.0)
        self.assertLessEqual(value, 100.0)

    def test_fast_movement_responds_more_than_slow(self):
        slow = OneEuroFilter()
        fast = OneEuroFilter()
        slow.filter(0.0, 0.0)
        fast.filter(0.0, 0.0)
        timestamp = 0.033

        slow_value = slow.filter(1.0, timestamp)
        fast_value = fast.filter(100.0, timestamp)

        self.assertGreater(fast_value / 100.0, slow_value / 1.0)


class SmootherTests(unittest.TestCase):
    def _target(self, points, min_size=10):
        return Portal.from_points(points, 640, 480, min_size=min_size)

    def test_first_update_matches_target(self):
        smoother = PortalSmoother(min_size=10)
        points = [(100, 100), (200, 200)]
        self.assertEqual(
            smoother.update("portal", points, 640, 480, timestamp=0.0),
            self._target(points),
        )

    def test_smoothing_moves_toward_target(self):
        smoother = PortalSmoother(min_size=10, deadband=0.0)
        smoother.update("portal", [(100, 100), (200, 200)], 640, 480, timestamp=0.0)
        portal = smoother.update(
            "portal", [(300, 300), (400, 400)], 640, 480, timestamp=0.1
        )
        target = self._target([(300, 300), (400, 400)])
        self.assertLess(portal.bbox[0], target.bbox[0])
        self.assertLess(portal.bbox[1], target.bbox[1])

    def test_deadband_ignores_tiny_moves(self):
        smoother = PortalSmoother(min_size=10, deadband=3.0)
        first = smoother.update(
            "portal", [(100, 100), (200, 200)], 640, 480, timestamp=0.0
        )
        second = smoother.update(
            "portal", [(101, 101), (201, 201)], 640, 480, timestamp=0.1
        )
        self.assertEqual(first, second)

    def test_four_point_update(self):
        smoother = PortalSmoother(min_size=10)
        points = [(100, 100), (300, 100), (300, 300), (100, 300)]
        self.assertEqual(
            smoother.update("portal", points, 640, 480, timestamp=0.0),
            self._target(points),
        )

    def test_forget_and_reset(self):
        smoother = PortalSmoother(min_size=10)
        smoother.update("portal", [(10, 10), (60, 60)], 640, 480, timestamp=0.0)
        self.assertEqual(smoother.keys(), ["portal"])
        smoother.forget("portal")
        self.assertEqual(smoother.keys(), [])
        smoother.update("portal", [(10, 10), (60, 60)], 640, 480, timestamp=0.1)
        smoother.reset()
        self.assertEqual(smoother.keys(), [])


if __name__ == "__main__":
    unittest.main()
