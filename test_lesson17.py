import json
import unittest
from unittest.mock import patch

import torch

import lesson17 as lab
from lesson17 import PUSHES, UNSEEN, generator, world


class OccludedWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_hidden_event_and_shared_start(self):
        _, secret = world.scenes(512, generator(731))
        path = world.play(secret, PUSHES)
        self.assertTrue(world.hidden(path[:, :, 1:4, 0]).all())
        self.assertEqual(set(zip(secret[4].tolist(), secret[5].tolist())),
                         {(k, t) for k in range(3) for t in (2, 3)})
        torch.testing.assert_close(path[:, :, :4], path[:, :1, :4].expand(-1, len(PUSHES), -1, -1))
        self.assertFalse(torch.equal(path[:, 0, 4], path[:, 1, 4]))

    def test_same_views_different_events_same_plan(self):
        visible, secret = world.scenes(5, generator(711))
        other = (*secret[:4], (secret[4] + 1) % 3, 5 - secret[5], torch.ones_like(secret[6]) * .1)
        with patch.object(world, "scenes", return_value=(visible, secret)):
            a = lab.evaluate(77, 5)
        with patch.object(world, "scenes", return_value=(visible, other)):
            b = lab.evaluate(77, 5)
        for i in (0, 1, 2):
            torch.testing.assert_close(a[i], b[i])
        self.assertFalse(torch.equal(a[3], b[3]))

    def test_probability_and_action_controls(self):
        visible, _ = world.scenes(19, generator(701))
        paths, p, bits, choice = lab.plan(visible, generator(702))
        self.assertEqual(tuple(paths.shape), (19, 17, 24, 15, 2))
        self.assertEqual(tuple(p.shape), (19, 17, 3, 177))
        self.assertTrue((p > 0).all())
        torch.testing.assert_close(p.sum(-1), torch.ones_like(p[..., 0]))
        self.assertTrue(((bits >= 0) & (bits <= torch.log2(torch.tensor(3.)) + 1e-5)).all())
        self.assertEqual(choice["passive"].sum(), 0)
        torch.testing.assert_close(choice["active"], bits[:, 1:].argmax(-1) + 1)
        torch.testing.assert_close(PUSHES[choice["active"]].norm(dim=-1),
                                   PUSHES[choice["matched"]].norm(dim=-1))
        torch.testing.assert_close(choice["random"] % 8, choice["matched"] % 8)

    def test_first_sighting_and_deadline(self):
        path = torch.full((1, 3, 15, 2), 16.)
        self.assertTrue((lab.camera(path) == UNSEEN).all())
        path[0, 0, 14] = torch.tensor([23., 30.])
        path[0, 1, 4] = torch.tensor([9., 2.])
        path[0, 1, 5:] = torch.tensor([26., 20.])
        path[0, 2, 4:, 0] = torch.tensor([10., 22.] * 5 + [10.])
        self.assertEqual(lab.camera(path).tolist(), [[175, 0, 176]])

    def test_absence_not_counted_twice_and_no_future_leak(self):
        # 第 4 帧、第 5 帧的两个格子及全程未见。三行各自和为 1。
        p = torch.zeros(3, UNSEEN + 1)
        p[:, [0, 16, 17, 176]] = torch.tensor([[.6, .2, .1, .1], [.3, .1, .3, .3], [.1, .1, .2, .6]])
        full, clock = lab.beliefs(p.expand(1, 3, -1, -1), torch.tensor([[16, 17, 176]]))
        for view in (full, clock):
            torch.testing.assert_close(view[:, :, :4], torch.full((1, 3, 4, 3), 1 / 3))
            torch.testing.assert_close(view[0, :, 4], torch.tensor([.2, .35, .45]).expand(3, -1))
            torch.testing.assert_close(view[0, :, 5:], view[0, :, 5:6].expand(-1, 10, -1))
            torch.testing.assert_close(view[0, 2, -1], torch.tensor([.1, .3, .6]))
        torch.testing.assert_close(full[0, 0, 5], torch.tensor([.5, .25, .25]))
        torch.testing.assert_close(clock[0, :2, 5], torch.tensor([.3, .4, .3]).expand(2, -1))
        self.assertFalse(torch.equal(full[0, 0, 5], full[0, 1, 5]))

    def test_saved_demo_and_exam(self):
        saved = json.loads((lab.RUNS / "lesson17.json").read_text("utf8"))
        result = lab.run_experiment(saved["seed"])
        self.assertEqual(result["groups"], saved["groups"])
        self.assertEqual(result["exam"]["n"], 256)
        for a, b in zip(result["actions"], saved["actions"], strict=True):
            self.assertEqual((a["visibleAt"], a["side"], a["band"]), (b["visibleAt"], b["side"], b["band"]))
            torch.testing.assert_close(torch.tensor(a["belief"]), torch.tensor(b["belief"]), atol=1e-4, rtol=0)
        for name, metrics in result["exam"]["groups"].items():
            for key, value in metrics.items():
                self.assertAlmostEqual(value, saved["exam"]["groups"][name][key], places=4)


if __name__ == "__main__":
    unittest.main()
