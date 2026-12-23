"""第四十八课。对同一动作分别结算两套后续策略，检查记忆与切换条件。"""
import unittest

import torch

from lesson48_value import Continuation, compare, inputs, predictions, run, targets, visible

SETTINGS = dict(fee=[.15, .08], goal=.1, margin=.01, evidence=.1)


def sample():
    data = {}
    for i, (actions, width) in enumerate(((2, 19), (3, 28), (3, 17))):
        shape = (2, 2, 3)[:i+1]
        data[f"x{i}"] = torch.zeros(*shape, actions, width)
        data[f"v{i}"] = torch.zeros(*shape, 5, 3)
        c = torch.zeros(*shape, 6, dtype=torch.long)
        c[..., 1] = 1
        data[f"c{i}"] = c
    # 第一局开场选旧，第二局开场选新。除非另行指定，观察不提供新证据。
    data["c0"][1, 5] = 1
    prior = torch.tensor([.25, .125, .125, .25, .25])
    data["x1"][..., 15:20] = prior
    data["x2"][..., 8:13] = prior
    return data


class ContinuationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(480)
            cls.model = Continuation(True).eval()

    def test_targets_follow_each_controller(self):
        d = sample()
        # 末推 2 同时达成两项目标，但两套控制器均未选择它。
        d["strict"] = torch.zeros(2, 2, 3, 3, dtype=torch.bool)
        d["hit"] = torch.zeros_like(d["strict"])
        d["strict"][..., [0, 2]] = True
        d["hit"][..., 1:] = True
        d["c2"][0, 0, 1, :2] = torch.tensor([1, 0])
        end = targets(d, 2)
        mid = targets(d, 1)
        self.assertEqual(end[0, 0, 0, :, 0].tolist(), [[1, 0], [0, 1], [1, 1]])
        self.assertEqual(mid[0, 0].tolist(), [[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[1, 0], [0, 1]]])
        self.assertEqual(compare(mid, d["c1"], 1)[0].tolist(), [[0, 0], [-1, 1]])
        self.assertEqual(compare(end, d["c2"], 2)[0, 0, 1].tolist(), [1, -1])

    def test_no_future_or_other_branch_input(self):
        d = sample()
        x = visible(dict(d, strict=True, hit=True, truth=4))
        self.assertEqual(set(x), set(d))
        pred = predictions(x, self.model)
        before = run(x, pred, SETTINGS)
        # 保留首推 0 的第16帧输入，改变另一条首推的观察和全部未来输入。
        for name in ("x", "v", "c"):
            x[name+"1"][:, 1] = 1
            x[name+"2"].fill_(1)
        altered = predictions(x, self.model)
        after = run(x, altered, SETTINGS)
        self.assertTrue(torch.equal(before["c0"], after["c0"]))
        self.assertTrue(torch.equal(before["c1"][:, 0], after["c1"][:, 0]))
        for k in pred[0]:
            self.assertTrue(torch.equal(pred[0][k][:, 0], altered[0][k][:, 0]), k)

    def test_lock_and_evidence_gate(self):
        d = sample()
        # 一条首推在第16帧定位。第48帧仍已定位，只有第二推 1 刚刚进球。
        d["x1"][:, 1, :, 20] = 1
        d["x2"][:, 1, :, :, 13] = 1
        d["x2"][:, 1, 1, :, 15] = 1
        pred = predictions(d, self.model)
        pred[0]["diff"][:] = torch.tensor([.2, 0.])
        pred[1]["diff"][:] = torch.tensor([-.2, 0.])
        out = run(d, pred, SETTINGS)
        for stage in range(3):
            source = out[f"source{stage}"][..., 3]
            self.assertTrue((source[0] == 0).all() and (source[1] == 1).all())
            self.assertTrue(torch.equal(out[f"c{stage}"][..., 3], source))
        self.assertEqual(out["source1"][0, :, 5].tolist(), [1, 1])
        self.assertEqual(out["source1"][0, :, 6].tolist(), [0, 1])
        self.assertEqual(out["source2"][0, 1, :, 6].tolist(), [1, 0, 1])

    def test_probability_shift_around_threshold(self):
        d = sample()
        shift = torch.tensor([.09, .11])[:, None]
        d["x1"][0, :, :, 15] -= shift
        d["x1"][0, :, :, 19] += shift
        pred = predictions(d, self.model)
        torch.testing.assert_close(pred[0]["evidence"][0], shift[:, 0])
        pred[0]["diff"][:] = torch.tensor([.2, 0.])
        self.assertEqual(run(d, pred, SETTINGS)["source1"][0, :, 6].tolist(), [0, 1])

    def test_memory_is_local_and_changes_commitment(self):
        d = sample()
        no_memory = inputs(d, 2, False)
        remembered = inputs(d, 2, True)
        d["x0"][0, 1, 1] = 1
        d["x1"][0, 1, 2, 4] = .7
        self.assertTrue(torch.equal(no_memory, inputs(d, 2, False)))
        changed = inputs(d, 2, True) != remembered
        self.assertFalse(changed[0, 0].any())
        self.assertEqual(changed[0, 1, :, 0].sum(-1).tolist(), [1, 1, 2])
        # 改道收益 .01 在低承诺时超过 .005，高承诺时达不到 .015。
        d["v1"][..., 0] = .01
        out = run(d, predictions(d, self.model), SETTINGS)
        self.assertEqual(out["source1"][0, :, 4].tolist(), [1, 0])


if __name__ == "__main__":
    unittest.main()
