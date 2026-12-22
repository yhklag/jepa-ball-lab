"""第三十三课历史复盘。核对不等长的配对统计和上课三批重放。"""
import unittest

import torch

from lesson33_history import compare, summarize


class HistoryTest(unittest.TestCase):
    def test_unequal_clusters(self):
        # 两台分别入选三次和一次，命中净增 2 和 −1。台内重复不能当作独立样本。
        mask = torch.tensor([[1, 1], [1, 0], [1, 0]], dtype=torch.bool)
        cold = torch.tensor([[0, 1], [0, 0], [1, 0]], dtype=torch.bool)
        warm = torch.tensor([[1, 0], [1, 1], [1, 1]]).bool()
        hit = torch.stack([cold, warm, cold, warm], -1)
        result = compare(hit, mask.float(), mask)
        self.assertEqual(result["hits"], [2, 3, 2, 3])
        self.assertEqual(result["warmCold"], dict(helped=2, hurt=1, delta=.25, se=.625))
        self.assertEqual(result["weight"], 1.)
        self.assertEqual(result["gateCold"]["se"], 0.)
        self.assertEqual(result["gateEqual"], dict(helped=1, hurt=2, delta=-.25, se=.625))

    def test_replay(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        result = summarize("cpu")
        self.assertEqual((result["n"], result["rounds"]), (192, 96))
        for label, n, counts, helped, hurt in (("fresh", 1516, [123, 97], 8, 34),
                                              ("old", 4116, [384, 976], 664, 72)):
            row = result[label]
            self.assertEqual(row["n"], n)
            self.assertEqual(row["hits"][:2], counts)
            self.assertEqual(row["warmCold"]["helped"], helped)
            self.assertEqual(row["warmCold"]["hurt"], hurt)
            self.assertTrue(0 <= row["weight"] <= 1)
            for k, name in ((0, "gateCold"), (1, "gateWarm"), (3, "gateEqual")):
                diff = row["hits"][2] - row["hits"][k]
                self.assertEqual(row[name]["helped"] - row[name]["hurt"], diff)
                self.assertEqual(row[name]["delta"], round(diff/n, 7))
            total = torch.tensor([r[label]["hits"] for r in result["runs"]]).sum(0)
            self.assertEqual(total.tolist(), row["hits"])


if __name__ == "__main__":
    unittest.main()
