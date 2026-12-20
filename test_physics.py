import os
import unittest

import torch

from physics import CONTEXT, FUTURE, RADIUS, SIZE, baseline, render, rollout, sample


class PhysicsTests(unittest.TestCase):
    def test_reflection(self):
        # 同时撞到右墙和上墙，两个速度分量都反向，速率不变。
        xy = rollout(torch.tensor([[29.4, 2.6]]), torch.tensor([[1.0, -1.0]]), 4)
        expected = torch.tensor([[[29.4, 2.6], [30.4, 1.6], [29.4, 2.6], [28.4, 3.6]]])
        torch.testing.assert_close(xy, expected)

    def test_sample(self):
        for fast, low, high in [(False, 0.75, 2.0), (True, 2.6, 3.4)]:
            xy = sample(256, torch.Generator().manual_seed(8), fast)
            self.assertEqual(xy.shape, (256, CONTEXT + FUTURE, 2))
            self.assertEqual(xy.dtype, torch.float32)
            self.assertTrue((xy >= RADIUS).all() and (xy <= SIZE - RADIUS).all())
            # 撞墙所在帧的净位移可能变短，取每段最大的单帧位移检查速率。
            speed = xy.diff(dim=1).norm(dim=-1).amax(dim=1)
            self.assertTrue((speed >= low).all() and (speed <= high).all())
            torch.testing.assert_close(xy, sample(256, torch.Generator().manual_seed(8), fast))

    def test_pixels(self):
        image = render(torch.tensor([10.5, 5.5]))
        self.assertEqual(image.shape, (SIZE, SIZE))
        self.assertEqual(image.dtype, torch.float32)
        self.assertEqual(image[5, 10].item(), 1)
        self.assertAlmostEqual(image[5, 12].item(), 0.1, places=5)
        self.assertEqual(image[10, 5].item(), 0)

    def test_baseline_cannot_see_the_future(self):
        xy = rollout(torch.tensor([[23., 10.]]), torch.tensor([[2., -1.]]), CONTEXT + FUTURE)
        expected = xy[:, CONTEXT:].clone()
        xy[:, CONTEXT:] = torch.nan
        torch.testing.assert_close(baseline(xy), expected)
        torch.testing.assert_close(baseline(xy[:, :CONTEXT]), expected)

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_gpu(self):
        xy = sample(4, torch.Generator(device="cuda").manual_seed(8))
        frames = render(xy)
        self.assertTrue(frames.is_cuda and baseline(xy).is_cuda)
        self.assertEqual(frames.shape, (4, CONTEXT + FUTURE, SIZE, SIZE))
        torch.testing.assert_close(frames.cpu(), render(xy.cpu()))


if __name__ == "__main__":
    unittest.main()
