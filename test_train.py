"""CPU checks for chunk boundaries and deterministic robot-policy input shapes."""

import unittest
from unittest.mock import patch
import train
import numpy as np
import torch
import cv2


class Checks(unittest.TestCase):
    def test_windows(self):
        n = train.H + 1
        ok, b = cv2.imencode(".png", np.zeros((8, 8, 3), np.uint8))
        self.assertTrue(ok)
        views = [{"bytes": b.tobytes()}] * n
        with patch("train.pq.read_table") as read:
            read.return_value.to_pydict.return_value = dict(
                image=views,
                wrist_image=views,
                state=[[0] * 8] * n,
                actions=[[i] * 7 for i in range(n)],
                task_index=[19] * n,
            )
            x, s, a = train.episode("test")
        self.assertEqual(x.shape, (2, 64, 64, 6))
        self.assertEqual(s.shape, (2, 8))
        np.testing.assert_array_equal(a[:, :, 0], [range(n - 1), range(1, n)])

    def test_models(self):
        torch.manual_seed(42)
        for flow in (False, True):
            model = train.Policy(flow)
            c = model.context(torch.zeros(2, 6, 64, 64), torch.zeros(2, 8))
            target = torch.ones(2, train.H * 7)
            loss = model.loss(c, target)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertEqual(model.sample(c).shape, target.shape)


if __name__ == "__main__":
    unittest.main()
