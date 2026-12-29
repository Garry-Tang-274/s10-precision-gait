"""Local ABI/transition assertions, deliberately separate from physical evidence."""

import unittest
import numpy as np
from native import Native


class TestGait(unittest.TestCase):
    def setUp(self):
        self.g = Native().lib
        self.o = np.zeros(57, np.float32)
        self.o[5] = -1.0
        self.base = np.linspace(-0.5, 0.5, 16, dtype=np.float32)

    def tick(self, cmd=(0.05, 0, 0), frame=200, yaw=0.0):
        self.o[6:9] = cmd
        before = self.o.copy()
        a = self.base.copy()
        w = self.g.tick_gait(self.o, yaw, frame, a)
        self.assertTrue(np.array_equal(before, self.o, equal_nan=True))
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue(0.0 <= w <= 1.0)
        if w == 0.0:
            np.testing.assert_array_equal(a, self.base)
        return w, a

    def test_bypass_and_first_frames(self):
        for frame in range(150):
            self.assertEqual(self.tick(frame=frame)[0], 0.0)
        for c in ((0, 0, 0), (0.001, 0, 0), (0.55, 0, 0), (0, 0.24, 0), (0, 0, 0.2)):
            self.assertEqual(self.tick(c)[0], 0.0)
        self.o[5] = -0.93
        self.assertEqual(self.tick()[0], 0.0)

    def test_reset_and_invalid(self):
        first = self.tick()[1]
        for _ in range(30):
            self.tick((0, 0.05, 0))
        self.g.reset_gait()
        np.testing.assert_array_equal(first, self.tick()[1])
        self.assertEqual(self.tick(yaw=float("nan"))[0], 0.0)
        self.o[31] = np.inf
        self.assertEqual(self.tick()[0], 0.0)
        self.o[31] = 0.0
        np.testing.assert_array_equal(first, self.tick()[1])

    def test_release(self):
        for _ in range(90):
            self.tick((0, 0.05, 0))
        weights = [self.tick((0.55, 0, 0))[0] for _ in range(120)]
        self.assertGreater(weights[0], 0.0)
        self.assertTrue(all(v == 0 for v in weights[-8:]))
        self.assertEqual(self.tick((0, 0, 0))[0], 0.0)

    def test_unsafe_latches_exit(self):
        for _ in range(90):
            self.tick((0, 0.05, 0))
        self.o[5] = -0.95
        self.tick()
        self.o[5] = -1.0
        self.assertIn(0.0, [self.tick()[0] for _ in range(12)])

    def test_stall_releases_trim(self):
        # Motionless encoders while requesting a slow roll. This is an ABI
        # fixture, not a physical load test.
        series = np.array([-self.tick()[1][12:].mean() * 0.405 for _ in range(180)])
        self.assertGreater(series.max(), 0.15)
        self.assertLess(abs(series[-1] - 0.05), 0.001)
        for _ in range(35):
            self.tick((0.0, 0.0, 0.0))
        rev = [-self.tick((-0.05, 0.0, 0.0))[1][12:].mean() * 0.405 for _ in range(45)]
        self.assertLess(min(rev), -0.14)

    def test_heading_wrap(self):
        def replay(offset):
            self.g.reset_gait()
            self.o[2] = 0.05 * 0.25
            return np.array(
                [
                    self.tick((0, 0, 0.05), yaw=(offset + i * 0.001 + np.pi) % (2 * np.pi) - np.pi)[1]
                    for i in range(100)
                ]
            )

        np.testing.assert_allclose(replay(0.0), replay(3.1), atol=1.0e-6, rtol=1.0e-6)


if __name__ == "__main__":
    unittest.main()
