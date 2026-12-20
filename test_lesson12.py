"""第十二课的主动探索、信息增益与实验次数。"""

import unittest
from unittest.mock import patch

import torch

import lesson12 as lab


class LessonTwelveTests(unittest.TestCase):
    def test_expected_information_is_about_the_world(self):
        prior = torch.tensor([[.5, .5], [.75, .25], [1., 0.]])
        # 三种动作分别给出与世界无关的随机读数、75% 可靠的读数和完全分离的读数。
        probs = torch.zeros(3, 3, 2, 16)
        probs[:, 0, :, :2] = .5
        probs[:, 1, :, :2] = torch.tensor([[.75, .25], [.25, .75]])
        probs[:, 2, :, :2] = torch.eye(2)
        torch.testing.assert_close(lab.entropy(prior), torch.tensor([1., .8112781, 0.]))
        # 有噪声时，第二行的预期增益是 H(5/8) - H(3/4) 比特。
        expected = torch.tensor([[0., .1887219, 1.], [0., .1431559, .8112781], [0., 0., 0.]])
        torch.testing.assert_close(lab.information(prior, probs), expected)

    def test_bayes_update_can_increase_uncertainty(self):
        prior = torch.tensor([[.75, .25], [.75, .25]])
        chosen = torch.zeros(2, 2, 16)
        chosen[:, :, :2] = torch.tensor([[.75, .25], [.25, .75]])
        post = lab.posterior(prior, chosen, torch.tensor([0, 1]))
        torch.testing.assert_close(post, torch.tensor([[.9, .1], [.5, .5]]))
        self.assertGreater(lab.entropy(post)[1], lab.entropy(prior)[1])

    def test_camera_grid_includes_edges_and_tails(self):
        ends = torch.tensor([[[[4., 12.], [28., 20.]], [[-5., 2.], [37., 42.]]]])
        probs = lab.likelihood(ends, torch.tensor([[1., 2.], [2., 1.]]))
        self.assertEqual(probs.shape, (1, 2, 2, 16))
        self.assertTrue((probs >= 0).all())
        torch.testing.assert_close(probs.sum(-1), torch.ones_like(probs[..., 0]))
        torch.testing.assert_close(probs.argmax(-1), torch.tensor([[[4, 11], [0, 15]]]))

    @patch.object(lab, "OPENINGS", 1)
    def test_action_before_observation_and_stop(self):
        # 同一开场在每个隐藏环境中各出一题。只允许真正执行选中的动作。
        with patch.object(lab, "execute", wraps=lab.execute) as calls:
            run = lab.run_experiment(73)
        actual = sum(len(c.args[0]) for c in calls.call_args_list)
        self.assertEqual(actual, sum(s["trials"] for s in run["stats"].values()))
        first = run["cases"][0]["active"][0]
        self.assertTrue(any(c["active"][0]["cell"] != first["cell"] for c in run["cases"]))
        for case in run["cases"]:
            for key in ("past", "gains", "action"):
                self.assertEqual(case["active"][0][key], first[key])
            for strategy, rows in case.items():
                self.assertLessEqual(len(rows), lab.LIMIT)
                self.assertTrue(rows[-1]["stopped"] or len(rows) == lab.LIMIT)
                for i, row in enumerate(rows):
                    if i:
                        self.assertFalse(rows[i - 1]["stopped"])
                        self.assertEqual(row["before"], rows[i - 1]["after"])
                    self.assertEqual(row["stopped"], max(row["after"]) >= lab.CONFIDENCE)
                    if strategy == "active":
                        self.assertEqual(row["gains"][row["action"]], max(row["gains"]))

    def test_threshold_is_not_a_guarantee_of_correctness(self):
        # 刚好达标且答对、达标却答错、用完预算仍不确定。
        p = torch.tensor([[.9, .1], [.95, .05], [.899, .101]], dtype=torch.float64)
        summary = lab.summarize(p, torch.tensor([2, 1, lab.LIMIT]), torch.tensor([0, 1, 0]))
        self.assertEqual((summary["solved"], summary["wrong"], summary["unsure"]), (1, 1, 1))
        self.assertEqual(summary["trials"], 3 + lab.LIMIT)
        self.assertEqual(summary["curve"], [0] + [1] * (lab.LIMIT - 1))


if __name__ == "__main__":
    unittest.main()
