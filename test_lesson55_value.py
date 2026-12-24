"""同样的单项成功率不保证共同成功。检查配对监督、校准与两轮审查。"""
import os
import unittest

import torch

import lesson55_value as value
from lesson55_world import refine


def examples(n, seed):
    x = torch.randn(n, 8, 50, generator=torch.Generator().manual_seed(seed))
    win = x[..., :4].transpose(1, 2) > 0
    win[:, 2] = win[:, 2, :1].clone()
    return dict(x=x, strict=win)


class Joint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.train = examples(64, 1)
        cls.cal = examples(32, 2)
        cls.model = value.fit(cls.train, cls.cal, gpu=False)

    def test_same_marginals_different_intersections(self):
        y = torch.zeros(2, 4, 3, dtype=torch.bool)
        y[0, 0, :] = True
        y[0, 1, 0] = y[1, 1, 1] = y[0, 1, 2] = True
        y[0, 3, 0] = True
        labels, change = value.labels(y)
        self.assertEqual(labels[:, :, 3:].mean(0).tolist(), [[.5, .5]]*3)
        self.assertEqual(labels[:, :, 0].mean(0).tolist(), [.5, 0., .5])
        self.assertEqual(labels[0, 0, :3].tolist(), [1., 1., 0.])
        self.assertEqual(change[0, 1].tolist(), [0., 1.])
        self.assertEqual(value.labels(y[:, :, [1, 0, 2]])[1][0, 1].tolist(), [1., 0.])

    def test_pair_identity_and_zero_change(self):
        y, z = value.labels(self.train["strict"])
        self.assertTrue(torch.equal(y[:, :, 0]-y[:, :1, 0], z[..., 0]-z[..., 1]))
        x = self.cal["x"].clone()
        x[:, 4] = x[:, 0]
        out = value.predict(self.model, x)
        for key in ("gain", "loss", "net"):
            self.assertFalse(out[key][:, [0, 4]].any())
        self.assertTrue((out["allFour"] <= out["triple"]).all())
        self.assertTrue((out["triple"] <= out["joint"]).all())

    def test_bad_labels(self):
        d = dict(self.train, strict=self.train["strict"][:, :3])
        with self.assertRaises(ValueError):
            value.fit(d, self.cal, gpu=False)

    def test_second_round_depends_on_weakness(self):
        cases = refine(torch.tensor([[.4, 0], [.65, 0], [1., -32], [1., 32]]))
        self.assertEqual(cases.shape, (4, 4, 2))
        torch.testing.assert_close(cases[0, :2, 0], torch.tensor([.35, .45]))
        torch.testing.assert_close(cases[1, :2, 0], torch.tensor([.6, .7]))
        self.assertEqual(cases[2, :, 1].tolist(), [-20., -45., -32., -32.])
        self.assertTrue(torch.equal(cases[3, :, 1], -cases[2, :, 1]))

    @unittest.skipUnless(os.getenv("JEPA_TEST_AMD") == "1", "需要 AMD OpenCL")
    def test_gpu_fit(self):
        gpu = value.fit(self.train, self.cal)
        self.assertIn("OpenCL", gpu["device"])
        x = examples(12, 7)["x"]
        output = value.predict(gpu, x)
        for key, v in value.predict(self.model, x).items():
            torch.testing.assert_close(v, output[key], atol=3e-4, rtol=3e-4)


if __name__ == "__main__":
    unittest.main()
