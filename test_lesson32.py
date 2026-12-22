"""第三十二课。核对速度与记忆在线更新、相同预算、观测权限和已付测量复算。"""
import json
import os
import unittest

import torch

from lesson20_train import precise_gpu
from lesson27 import instruments
import lesson32 as lab
import lesson32_eval as job
from lesson32_memory import infer, likelihood
from lesson32_world import prepare, schedule, STATES


class MemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.report = json.loads(lab.REPORT.read_text("utf8"))
        cls.cal = cls.report["cal"]
        cls.data, cls.tape = prepare(instruments("cpu"), 4, 7, "cpu", cls.cal)
        cls.mem, cls.log = lab.run_methods(cls.data, cls.tape, cls.cal)

    def test_joint_switch_and_no_future(self):
        rates = likelihood(self.cal, "cpu")
        torch.testing.assert_close(rates.sum(1), torch.ones_like(rates[:, 0]))
        # 独立枚举 42×42 状态转移，核对速度与接线的联合更新。
        env = (1-torch.eye(STATES))/(STATES-1)
        stay = torch.eye(STATES)
        transition = torch.kron(torch.tensor([[.96, .04], [.04, .96]]), stay)
        transition @= torch.block_diag(.99*stay+.01*env, .80*stay+.20*env)
        mass = torch.full((2*STATES,), .5/STATES)
        for t, (a, b, c) in enumerate(self.data["bits"][:, 0].int().tolist()):
            weight = rates[t%3, 4*a+2*b+c].mean(-1)
            mass = (mass @ transition) * weight.repeat(2)
            mass /= mass.sum()
            torch.testing.assert_close(mass.view(2, -1).sum(0), self.mem[3]["post"][t, 0])
        bits = self.data["bits"].clone()
        bits[40:] = ~bits[40:]
        alt = infer(bits, self.cal, 4)
        for key, values in self.mem[4].items():
            torch.testing.assert_close(values[:40], alt[key][:40])

    def test_archive_before_observation(self):
        mem = self.mem[4]
        saved = torch.zeros_like(mem["archive"][0])
        for t, p in enumerate(mem["post"]):
            torch.testing.assert_close(saved.amax(1), mem["strength"][t])
            torch.testing.assert_close(saved/saved.sum(1, keepdim=True).clamp_min(1e-12), mem["archive"][t])
            saved = torch.maximum(.99*saved, torch.where(p >= .65, p, 0.))
        self.assertTrue((saved > 0).any())
        self.assertFalse(self.mem[3]["archive"].any())
        for key in ("prior", "post", "sensor"):
            torch.testing.assert_close(mem[key].sum(-1), torch.ones_like(mem["change"]))
        self.assertTrue((self.mem[3]["hazard"][1:] >= .00999).all())
        self.assertTrue((self.mem[3]["hazard"] <= .20001).all())

    def test_both_change_and_recur(self):
        actual, _ = schedule(64, 320102)
        move, back, age = lab.masks(actual)
        self.assertTrue(back.any(0).all())
        self.assertTrue(torch.equal(move[1:], actual[1:]//3 != actual[:-1]//3))
        self.assertTrue(torch.equal(move[1:], actual[1:]%3 != actual[:-1]%3))
        self.assertFalse(age[move].any())
        self.assertFalse(back[0].any())
        self.assertTrue((self.log["left"] >= 0).all())
        self.assertTrue((self.log["left"] <= 2).all())
        self.assertTrue(torch.equal((3-self.log["count"]).cumsum(2), self.log["left"]))
        self.assertFalse(self.log["left"][:, :, -1].any())

    def test_paid_bits_and_joint_rescore(self):
        # 隐去真值，翻转所有六组都没买到的方向。实际决策不应改变。
        log = self.log
        paid = torch.zeros_like(self.tape["hit"])
        for m in range(len(lab.METHODS)):
            mask = torch.zeros_like(paid)
            for k in range(5):
                i, t = (log["count"][m] > k).nonzero(as_tuple=True)
                a = log["steps"][m, i, t, k, 0].long()
                self.assertFalse(mask[t, i, a].any())
                mask[t, i, a] = True
            self.assertEqual(int(mask.sum()), self.data["bits"].numel())
            paid |= mask
        self.assertTrue((~paid).any())
        _, second = lab.run_methods(self.data, {"hit": self.tape["hit"] ^ ~paid}, self.cal)
        for k in log:
            torch.testing.assert_close(log[k], second[k])
        # 用加权组自己的已购读数回算，须还原在线后验。
        copy = {k: v.clone() for k, v in log.items()}
        for k in ("count", "steps"):
            copy[k][4] = copy[k][5]
        torch.testing.assert_close(job.rescore(self.data, self.mem[5], copy), log["prob"][5])

    def test_demo_and_accounts(self):
        for i, demo in zip((1, 0), self.report["examples"], strict=True):
            actual = lab.describe(i, self.data, self.tape, self.mem, self.log)
            self.assertEqual(json.loads(json.dumps(actual)), demo)
        r = self.report
        for s in r["scores"]:
            self.assertEqual(sum(s["answers"]), r["rounds"]*r["n"])
            self.assertEqual(s["total"], 18*r["rounds"]*r["n"])
        self.assertEqual(r["reuse"]["returns"]*4, r["reuse"]["oldN"])
        transfer = torch.tensor(r["comparison"]["transfer"])
        self.assertEqual(transfer.sum(1).tolist(), r["scores"][4]["answers"])
        self.assertEqual(transfer.sum(0).tolist(), r["scores"][5]["answers"])

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_reproduce(self):
        with precise_gpu():
            base = instruments("cuda")
            for row in self.report["runs"]:
                data = job.batch(base, row["cal"], row["seed"])
                for k, v in job.report(data).items():
                    self.assertEqual(v, row[k])


if __name__ == "__main__":
    unittest.main()
