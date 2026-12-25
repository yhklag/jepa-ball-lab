"""独立核对同场配对、四轮执行标签、两阶段重搜收益和概率分辨力。"""
import json
from unittest import TestCase
from unittest.mock import patch

import torch

import lesson69_eval as job
import lesson69_value as value


class Training(TestCase):
    def test_paired_events_are_not_marginal_rates(self):
        labels = torch.tensor([[[1, 0, 0, 1], [0, 1, 0, 1], [1, 0, 0, 1]]], dtype=torch.bool)
        data = dict(labels=labels, normal=torch.tensor([[True, False, True]]))
        torch.testing.assert_close(value.outcomes(data), torch.tensor([[[0., 1., 1.], [0., 0., 0.]]]))
        torch.testing.assert_close(value.outcomes(data, 4), torch.tensor([[[.25, .25, 1.], [0., 0., 0.]]]))

    def test_four_round_archive(self):
        model = job.load_model()
        archive = job.archive.load_model()
        source = json.loads((job.RUNS/"lesson61.json").read_text("utf8"))
        truth = torch.cat([torch.tensor(b["stats"][4]["audit"]["four_strict"])[:, 1]
                           for b in (source, source["confirm"])])
        evidence = model["evidence"]
        ids, actual, ratios, missing = [torch.tensor(evidence[k]) for k in ("ids", "labels", "ratios", "missing")]
        self.assertEqual(actual.shape, (768, 3, 4))
        self.assertTrue(((ids[:, 0] == 0) & (ids[:, 1:] > 0).all(1)).all())
        self.assertTrue(torch.equal(actual[:, :, 0], truth.gather(1, ids)))
        self.assertEqual(model["trainSeeds"], archive["trainSeeds"])
        original = archive["evidence"]
        routes, records = torch.tensor(original["routes"]), torch.tensor(original["real"]).bool()
        for col in range(routes.shape[1]):
            rows, branches = (ids == routes[:, col, None]).nonzero(as_tuple=True)
            self.assertTrue(torch.equal(actual[rows, branches], records[rows, col]))
        self.assertTrue(torch.equal(missing, (ids[:, :, None] != routes[:, None, :]).all(2)))
        self.assertEqual(int(missing.sum()), model["training"]["missing"])
        for seed, ratio in zip(job.TRAIN, ratios.split(job.N), strict=True):
            gen = torch.Generator().manual_seed(64000000+seed)
            torch.testing.assert_close(ratio[:, 1:], .35+.35*torch.rand(job.N, 3, generator=gen))
            torch.testing.assert_close(ratio[:, 0], job.env.disturbance(job.N, seed, 1)[1])
        for a, b in (("single", "multi"), ("initial", "search")):
            for h, j in zip(model[a], model[b], strict=True):
                for k in ("mean", "std", "projection"):
                    self.assertEqual(h[k], j[k])

    def test_search_after_veto(self):
        # 第一行全池初选赢，否决后两边都输。第二行全池输，回退0号后反而独赢。
        data = dict(cap=torch.tensor([[0, 0, 1], [1, 0, 0]], dtype=torch.bool),
                    initial=torch.tensor([[0, 1], [0, 0]], dtype=torch.bool), x=torch.zeros(2, 2, 1))
        model = dict(multi=None, calibration=dict(penalty=.25, fee=.03))
        with patch.object(value.last, "predict", return_value=torch.tensor([[.3, 0., 0.], [0., .2, 0.]]*2)):
            before, after = value.search_labels(data, model)
        self.assertEqual(before.tolist(), [[1., 0.], [0., 0.]])
        self.assertEqual(after.tolist(), [[0., 0.], [1., 0.]])

    def test_rank_ties(self):
        y = torch.tensor([True, True, False, False])
        self.assertEqual(job.quality(torch.full((4,), .16), y)["auc"], .5)
        self.assertEqual(job.quality(torch.tensor([.4, .2, .2, .1]), y)["auc"], .875)
        self.assertIsNone(job.quality(y.float(), ~y & y)["auc"])

    def test_declined_and_unavailable_are_separate(self):
        report = json.loads(job.REPORT.read_text("utf8"))
        for batch in (report, report["confirm"], report["history"]):
            q = batch["diagnosis"]
            a = batch["audit"] if "audit" in batch else batch["stats"][4]["audit"]
            y = torch.tensor(a["four_strict"])[:, 1]
            m = torch.tensor(a["fault"]) == 1
            p = y[torch.arange(len(y)), torch.tensor(a["proposal"])]
            won = y[torch.arange(len(y)), torch.tensor(a["choice"])[:, 8]]
            st = q["stages"]
            self.assertEqual(st["ceiling"], int((m & (y[:, 0] | p)).sum()))
            self.assertEqual(st["veto"], int((m & ~y[:, 0] & p & ~won).sum()))
            self.assertEqual(st["ceiling"]-st["veto"]-st["spoiled"], int((m & won).sum()))
            self.assertEqual(st["closed"]+st["wrong"]+st["veto"]+st["saved"], q["possible"]+q["extra"])
