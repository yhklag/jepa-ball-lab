"""第70课。核对训练标签、互补名单、联合比较及加权后的自然频率校正。"""
import json
from unittest import TestCase

import torch

import lesson70_eval as job
import lesson70_value as value


class Learning(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.net = job.load_model()

    def test_complement_and_permission(self):
        x = torch.zeros(2, 9, 55)
        x[:, 0, 23] = x[:, 1, 23] = 1
        x[:, 4, 24] = x[:, 5, 25] = 1
        x[:, 8, 23:27] = 1
        old = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]])
        valid = torch.tensor([8, 9])
        menu = value.complement(x, valid, old)
        self.assertEqual(menu[0].tolist(), [0, 1, 4, 5])
        self.assertEqual(menu[1, 2], 8)
        x[0, 8] = 1e4
        self.assertTrue(torch.equal(menu, value.complement(x, valid, old)))

    def test_comparison_is_symmetric_in_other_routes(self):
        x = torch.rand((8, 4, 55), generator=torch.Generator().manual_seed(701))
        perm = torch.tensor([2, 0, 3, 1])
        torch.testing.assert_close(value.compare(x[:, perm]), value.compare(x)[:, perm])
        base = value.compare(x)
        x[:, 3, 23] += .5
        self.assertFalse(torch.equal(value.compare(x)[:, 0], base[:, 0]))
        self.assertTrue(torch.equal(value.compare(x)[:, 0, :55], base[:, 0, :55]))

    def test_keep_equalities_out_of_critical_samples(self):
        y = torch.zeros(4, 4, 6)
        y[1, :, 1] = 1
        y[2, :1, 1] = 1
        y[3, 1:, 1] = 1
        y[0, 2, 0] = 1
        self.assertEqual(value.critical(y).tolist(), [False, False, True, True])
        ids = torch.tensor([[0, 7, 3, 1]])
        _, order = value.rank(ids, torch.tensor([[.4, .5, .5, .5]]))
        self.assertEqual(order[0, :4].tolist(), [1, 3, 7, 0])

    def test_training_provenance(self):
        model = self.net
        self.assertEqual(model["trainSeeds"], list(job.TRAIN))
        self.assertEqual(model["scaleSeeds"], list(job.SCALE))
        self.assertEqual(model["calSeeds"], list(job.CAL))
        self.assertEqual(len(set(job.TRAIN+job.SCALE+job.CAL)), len(job.TRAIN+job.SCALE+job.CAL))
        d = model["evidence"]
        y, menus = torch.tensor(d["y"]).bool(), torch.tensor(d["ids"])
        offset = 0
        for lesson in range(61, 68):
            saved = json.loads((job.RUNS/f"lesson{lesson}.json").read_text("utf8"))
            for batch in (saved, saved["confirm"]):
                audit = batch["stats"][4]["audit"]
                seq = slice(offset, offset+3*job.N)
                ids = menus[seq]
                n = torch.arange(len(ids))[:, None]
                self.assertTrue((ids[:, 0] == 0).all())
                self.assertTrue((ids.sort(1).values.diff(dim=1) > 0).all())
                self.assertTrue((ids < torch.tensor(audit["counts"])[:, -1:]).all())
                strict = torch.tensor(audit["four_strict"]).transpose(1, 2)[n, ids]
                hits = torch.tensor(audit["four_hit"])[:, 0][n, ids]
                proof = torch.tensor(audit["proof"])[n, ids]
                self.assertTrue(torch.equal(y[seq, :, :4], strict))
                self.assertTrue(torch.equal(y[seq, :, 4], strict[:, :, 0] & strict[:, :, 1] & proof))
                self.assertTrue(torch.equal(y[seq, :, 5], hits))
                offset += len(ids)
        self.assertEqual(offset, len(y))
        stats = model["training"]
        active = int((y[:, :, 1].any(1) & ~y[:, :, 1].all(1)).sum())
        self.assertEqual(active, stats["critical"])
        self.assertEqual(stats["n"], len(y))
        self.assertAlmostEqual(stats["weightedShare"], 4*active/(len(y)+3*active), places=6)
        for a, b in zip(model["joint"], model["key"], strict=True):
            self.assertEqual(a["projection"], b["projection"])
            self.assertNotEqual(a["output"], b["output"])

    def test_pair_quality(self):
        report = json.loads(job.REPORT.read_text("utf8"))
        for batch in (report, report["confirm"]):
            audit = batch["stats"][4]["audit"]
            n = torch.where(torch.tensor(audit["fault"]) == 1)[0][:, None]
            ids = torch.tensor(audit["four"])[n[:, 0]]
            truth = torch.tensor(audit["four_strict"])[:, 1][n, ids]
            i, w, l = (truth[:, :, None] & ~truth[:, None, :]).nonzero(as_tuple=True)
            for k, row in zip(("point", "joint", "key"), batch["diagnosis"]["quality"], strict=True):
                p = torch.tensor(audit[k])[:, :, 1]
                p = p[n, ids] if k == "point" else p[n[:, 0]]
                self.assertEqual(row["pairs"], len(i))
                self.assertAlmostEqual(row["brier"], float((p-truth.float()).square().mean()))
                diff = p[i, w]-p[i, l]
                self.assertAlmostEqual(row["accuracy"], (int((diff > 0).sum())+.5*int((diff == 0).sum()))/len(i))

    def test_incremental_comparisons(self):
        report = json.loads(job.REPORT.read_text("utf8"))
        clocks = report["timing"]["batches"]
        for group, m in enumerate(report["timing"]["controls"], 3):
            self.assertEqual(m["group"], group)
            measured = sum(sorted(t["controls"][group-3] for t in b["repeats"])[1] for b in clocks)
            self.assertGreater(measured, 0.)
            self.assertAlmostEqual(measured, m["seconds"])
            net = 0
            for b in (report, report["confirm"]):
                rows = b["stats"][4]["rows"]
                net += rows[group]["byFault"][0]["strict"]-rows[2]["byFault"][0]["strict"]
            self.assertEqual(net, m["net"])
            self.assertAlmostEqual(m["perSecond"], net/measured)
