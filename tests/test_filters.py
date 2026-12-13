"""Unit tests for filters and portal compositing (no camera needed)."""

import unittest

import numpy as np

from src.filters import (
    FILTER_ALIASES,
    FILTERS,
    apply_to_portal,
    next_filter,
    portal_mask,
    rounded_rect_mask,
)
from src.portal import Portal


class FilterTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.image = rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)

    def test_all_filters_preserve_shape_and_dtype(self):
        for name, filter_fn in FILTERS.items():
            with self.subTest(filter=name):
                out = filter_fn(self.image)
                self.assertEqual(out.shape, self.image.shape)
                self.assertEqual(out.dtype, np.uint8)

    def test_none_is_identity(self):
        np.testing.assert_array_equal(FILTERS["none"](self.image), self.image)

    def test_filter_cycle_wraps(self):
        self.assertEqual(next_filter("none"), "grayscale")
        self.assertEqual(next_filter("edges"), "none")
        self.assertEqual(next_filter("unknown"), "grayscale")

    def test_numeric_aliases(self):
        self.assertEqual(FILTER_ALIASES["1"], "grayscale")
        self.assertEqual(FILTER_ALIASES["2"], "rainbow")
        self.assertIn("rainbow", FILTERS)

    def test_rounded_mask_shape_and_clamped_radius(self):
        mask = rounded_rect_mask((5, 5), 50)
        self.assertEqual(mask.shape, (5, 5))
        self.assertGreater(mask[2, 2], 0)

    def test_rounded_mask_zero_radius_is_full(self):
        mask = rounded_rect_mask((4, 6), 0)
        self.assertTrue(np.all(mask == 255))


class CompositeTests(unittest.TestCase):
    def test_apply_only_changes_portal_region(self):
        frame = np.full((120, 160, 3), 200, dtype=np.uint8)
        original = frame.copy()
        portal = Portal.from_points([(40, 30), (90, 70)], 160, 120, min_size=1)

        apply_to_portal(frame, portal, "invert", corner_radius=0)

        outside = np.ones((120, 160), dtype=bool)
        outside[30:71, 40:91] = False
        np.testing.assert_array_equal(frame[outside], original[outside])
        self.assertFalse(np.array_equal(frame[30:71, 40:91], original[30:71, 40:91]))

    def test_rounded_corners_keep_corner_pixels(self):
        frame = np.full((120, 160, 3), 200, dtype=np.uint8)
        original = frame.copy()
        portal = Portal.from_points([(40, 30), (90, 70)], 160, 120, min_size=1)

        apply_to_portal(frame, portal, "invert", corner_radius=10)

        # Extreme corner falls outside the rounded mask, so it is untouched.
        np.testing.assert_array_equal(frame[30, 40], original[30, 40])
        # Center is inside the portal and gets inverted.
        self.assertNotEqual(tuple(frame[50, 65]), tuple(original[50, 65]))

    def test_polygon_masks_outside_its_shape(self):
        frame = np.full((120, 120, 3), 200, dtype=np.uint8)
        original = frame.copy()
        diamond = Portal(((20, 60), (60, 20), (100, 60), (60, 100)))

        apply_to_portal(frame, diamond, "invert", corner_radius=0)

        # Bounding-box corner is outside the diamond: untouched.
        np.testing.assert_array_equal(frame[20, 20], original[20, 20])
        # Diamond center is filtered.
        self.assertNotEqual(tuple(frame[60, 60]), tuple(original[60, 60]))

    def test_portal_mask_shape_matches_bbox(self):
        portal = Portal(((20, 60), (60, 20), (100, 60), (60, 100)))
        mask = portal_mask(portal)
        _, _, width, height = portal.bbox
        self.assertEqual(mask.shape, (height, width))

    def test_degenerate_portal_is_safe(self):
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        portal = Portal(((5, 5), (5, 5), (5, 5)))
        apply_to_portal(frame, portal, "invert")
        self.assertEqual(frame.shape, (10, 10, 3))


if __name__ == "__main__":
    unittest.main()
