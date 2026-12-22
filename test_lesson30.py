"""第三十课。校准可见性、两步决策、接线隔离和 CUDA 复验。"""
import json
import os
import unittest

import torch

import lesson30 as lab
import lesson30_eval as evaluate
import lesson30_wiring as wire
from lesson30_world import FIXTURES, hidden, wiring_trials


class Lesson30Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.demo = json.loads(lab.REPORT.read_text("utf8"))
        cls.cal = cls.demo["runs"][0]["cal"]
        visible, exam = lab.scenes(lab.instruments("cpu"), 32, 7, "cpu")
        cls.c = lab.candidates(visible, cls.cal)
        cls.tape = hidden(exam, 7)
        cls.runs = lab.run_methods(cls.c, cls.tape)

    def test_two_step_risk_matches_scalar_tree(self):
        p = torch.tensor([.22, .18, .27, .33], dtype=torch.double)
        features = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]], dtype=p.dtype)
        table = p.new_tensor([[.1, .5, .2], [.25, .8, .4], [.91, .3, .3], [.4, .6, .1]])
        allowed = ~torch.eye(3, dtype=torch.bool)

        def stop(q):
            w0, w1, ok, fault = features @ q
            return min(w0, w1, lab.WAIT * sum(q)) + min(ok * lab.FALSE, fault * lab.MISS)

        for forced in (True, False):
            _, values = lab.costs(p[None], table[None], features, allowed[None], False, forced)
            for a in range(3):
                expected = lab.FEE
                for like in (table[:, a], 1-table[:, a]):
                    q = p * like
                    future = [lab.FEE * sum(q) + stop(q * table[:, b]) + stop(q * (1-table[:, b]))
                              for b in range(3) if b != a]
                    if not forced:
                        future.append(stop(q))
                    expected += min(future)
                self.assertAlmostEqual(float(values[0, a]), float(expected), places=8)

    def test_permitted_actions_and_ledger(self):
        for m, (events, answer, alarm, final_loss) in enumerate(self.runs):
            for i in range(len(answer)):
                live = [s for s in events if s["live"][i]]
                if m < 4:
                    self.assertEqual(len(live), 3)
                self.assertIn(len(live), (1, 2, 3))
                self.assertEqual(len(set(int(s["pick"][i]) for s in live if s["gate"][i]) |
                                     {int(live[0]["pick"][i])}),
                                 1 + sum(int(s["gate"][i]) != 0 for s in live))
                if m in (1, 2):
                    self.assertEqual(int(live[1]["gate"][i]), 0)
                    self.assertNotEqual(int(live[2]["gate"][i]), 0)
                for s in live[1:]:
                    g, pick = int(s["gate"][i]), int(s["pick"][i])
                    if g:
                        self.assertIn(pick, self.c["design"][i//2, 8*(g-1):8*g].tolist())
                    else:
                        self.assertIn(pick, range(len(FIXTURES)))
                    if m == 4:
                        self.assertEqual(float(s["loss"][i, int(g == 0)]), float(s["loss"][i].min()))
                if m == 4:
                    self.assertAlmostEqual(float(final_loss[i, 3 if answer[i] < 0 else 2]),
                                           float(final_loss[i].min()))
                self.assertEqual(bool(alarm[i]), float(live[-1]["post"][i, 3]) >= .6)

    def test_unpaid_observations_do_not_affect_plans(self):
        tape = self.tape
        for method, (steps, ans, _, _) in enumerate(self.runs):
            hit, known = ~tape["hit"], ~tape["known"]
            for t, step in enumerate(steps):
                for i in torch.where(step["live"])[0].tolist():
                    k, side = divmod(i, 2)
                    g, j = step["gate"][i], step["pick"][i]
                    if t and g == 0:
                        known[k, 0, j] = tape["known"][k, 0, j]
                    else:
                        hit[k, side, g, j] = tape["hit"][k, side, g, j]
            changed = dict(hit=hit, known=known)
            after, verdict, _, _ = lab.run_methods(self.c, changed)[method]
            self.assertTrue(torch.equal(ans, verdict))
            for s, r in zip(steps, after, strict=True):
                for key in ("live", "gate", "pick", "post"):
                    self.assertTrue(torch.equal(s[key], r[key]))

    def test_delay_probe_and_unknown_wires(self):
        f = lab.fixture_rates(self.cal, "cpu")
        self.assertTrue(torch.equal(f[0, :2], f[3, :2]))
        self.assertGreater(f[0, 2] - f[3, 2], .99)
        self.assertEqual(set(self.tape["partner"].tolist()), {1, 2, 3})
        prior = lab.states(self.cal, "cpu")
        for g in (1, 2, 3):
            # 单门边际响应相等，不能靠某个编号的单独故障率认出接线。
            p = lab.auxiliary(f, prior, g)
            marginal = (p * prior[None, :, None]).sum(1)
            torch.testing.assert_close(marginal, marginal[:1].expand_as(marginal))

    def test_wiring_keeps_only_paid_history(self):
        n, rounds = 32, 8
        _, tape = wiring_trials(n, rounds, 184, "cpu")
        rows = torch.arange(n)
        paid = torch.zeros_like(tape)

        def read(t, gate, idx):
            paid[t, rows, gate, idx] = True
            return tape[t, rows, gate, idx]

        first = wire.follow(self.cal, n, rounds, 184, "cpu", True, read)
        self.assertTrue((paid.sum((2, 3)) == 3).all())
        self.assertTrue((paid.sum(3) <= 1).all())
        tape = torch.where(paid, tape, ~tape)
        second = wire.follow(self.cal, n, rounds, 184, "cpu", True, read)
        for (a, _), (b, _) in zip(first, second, strict=True):
            torch.testing.assert_close(a.sum(1), torch.ones(n))
            self.assertTrue(torch.equal(a, b))

    def test_accounting_and_replay(self):
        demo = self.demo
        self.assertEqual(demo["historical"]["old"]["n"], 1152)
        self.assertEqual(demo["historical"]["old"]["detect"], 306/1152)
        for part in ("historical", "fresh"):
            report = demo[part]
            for row in report["scores"]:
                right, bad, wait = row["counts"]
                caught, false = row["alarmCounts"]
                n = report["n"]
                self.assertEqual(right + bad + wait, n)
                self.assertEqual(sum(row["checkCounts"]), n)
                risk = (bad + wait*lab.WAIT + (report["broken"]-caught)*lab.MISS + false*lab.FALSE)/n
                self.assertAlmostEqual(risk + row["cost"]/3*lab.FEE, row["loss"], places=5)
        for ex in demo["examples"]:
            for run in ex["runs"]:
                self.assertEqual((len(run["steps"])-1)*lab.PRICE, run["cost"])
                self.assertEqual(run["steps"][-1]["action"], 3 if run["answer"] < 0 else 2)

    @unittest.skipUnless(os.environ.get("JEPA_TEST_CUDA") == "1", "显式开启 GPU 测试")
    def test_cuda_reproduce(self):
        run = self.demo["runs"][0]
        with evaluate.precise_gpu():
            data = evaluate.batch(lab.instruments("cuda"), self.cal, run["seed"])
            summary = evaluate.report(data)
            wiring = wire.summarize(self.cal, self.demo["wiring"]["seed"], "cuda")
        for current, saved in zip(summary["scores"], run["fresh"]["scores"], strict=True):
            for k in ("detect", "wrong", "loss", "cost"):
                self.assertAlmostEqual(current[k], saved[k], delta=.002)
        self.assertEqual(wiring["active"], self.demo["wiring"]["active"])


if __name__ == "__main__":
    unittest.main()
