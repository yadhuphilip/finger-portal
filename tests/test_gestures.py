"""Unit tests for clap detection (no camera or MediaPipe needed)."""

import unittest

from src.gestures import ClapDetector


class ClapDetectorTests(unittest.TestCase):
    def setUp(self):
        self.detector = ClapDetector(
            close_ratio=0.9, release_ratio=1.6, cooldown=0.4
        )

    @staticmethod
    def hands(distance, span=100.0):
        return [((0, 0), span), ((distance, 0), span)]

    def test_no_clap_without_two_hands(self):
        self.assertFalse(self.detector.update([], 0.0))
        self.assertFalse(self.detector.update([((0, 0), 100.0)], 0.0))

    def test_clap_fires_once_when_palms_meet(self):
        self.assertFalse(self.detector.update(self.hands(300), 0.0))
        self.assertTrue(self.detector.update(self.hands(50), 0.1))
        self.assertFalse(self.detector.update(self.hands(50), 0.2))

    def test_requires_separation_before_next_clap(self):
        self.detector.update(self.hands(300), 0.0)
        self.assertTrue(self.detector.update(self.hands(50), 0.1))
        self.assertFalse(self.detector.update(self.hands(50), 0.5))
        self.detector.update(self.hands(300), 0.6)
        self.assertTrue(self.detector.update(self.hands(50), 1.0))

    def test_cooldown_suppresses_fast_second_clap(self):
        self.detector.update(self.hands(300), 0.0)
        self.assertTrue(self.detector.update(self.hands(50), 0.1))
        self.detector.update(self.hands(300), 0.2)
        self.assertFalse(self.detector.update(self.hands(50), 0.3))

    def test_distance_is_normalised_by_hand_span(self):
        # Same 80 px gap: a clap for large hands, not for small hands.
        self.assertTrue(self.detector.update(self.hands(80, span=100.0), 0.0))
        other = ClapDetector()
        self.assertFalse(other.update(self.hands(80, span=40.0), 0.0))

    def test_invalid_ratios(self):
        with self.assertRaises(ValueError):
            ClapDetector(close_ratio=0)
        with self.assertRaises(ValueError):
            ClapDetector(close_ratio=1.0, release_ratio=1.0)
        with self.assertRaises(ValueError):
            ClapDetector(cooldown=-1)


if __name__ == "__main__":
    unittest.main()
