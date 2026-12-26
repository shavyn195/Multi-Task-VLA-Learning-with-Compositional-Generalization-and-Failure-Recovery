import unittest
import numpy as np
from compare_sweep import screen, base
from sweep import noise_for, plan


class RoundTests(unittest.TestCase):
    def test_shift(self):
        old = np.arange(10)[None, :, None]
        z = noise_for("reuse", np.full_like(old, 99), old, 2)
        np.testing.assert_array_equal(z.flatten(), [2, 3, 4, 5, 6, 7, 8, 9, 99, 99])

    def test_ensemble(self):
        a, k, gap = plan("both", np.ones((10, 7)), np.zeros((10, 7)), 5, 5)
        self.assertEqual((k, gap), (5, 1))
        self.assertTrue(
            (a[:5, :6] == 0.5).all() and (a[5:] == 1).all() and (a[:, 6] == 1).all()
        )

    def test_threshold(self):
        def metric(w, l):
            return dict(wins=w, lat=l, total=l)

        table = {
            base: metric(4, 100),
            "iid-2-10": metric(4, 80),
            "iid-10-5": metric(2, 100),
            "both-10-5": metric(4, 100),
            "student-2-10": metric(4, 79),
        }
        self.assertEqual(screen(table), ("iid-2-10", None))
        table["both-10-5"]["wins"] = 5
        self.assertEqual(screen(table), ("iid-2-10", "both-10-5"))
