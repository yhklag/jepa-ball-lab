"""第三十二课历史复盘。核对转移方向、三种预算分组和逐局错误清单。"""
import csv
import io
import json
import unittest
from unittest.mock import patch

import torch

from lesson31 import REPORT, instruments
from lesson32_history import summarize, transitions


class HistoryTest(unittest.TestCase):
    def test_transitions(self):
        # 旧错变对、旧错变缓、仍错与原先暂缓变错各一局。
        result = transitions(torch.tensor([3, 5, 4, 7]))
        self.assertEqual(result["matrix"], [[0, 0, 0], [1, 1, 1], [0, 1, 0]])
        self.assertEqual(result["newWrong"], 1)
        self.assertEqual(result["removedWrong"], 2)
        self.assertEqual(result["net"], -1)
        self.assertEqual(transitions(torch.tensor([], dtype=torch.long))["n"], 0)

    def test_replay_ledger(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        previous = json.loads(REPORT.read_text("utf8"))
        base = instruments("cpu")
        output = io.StringIO()
        with patch("pathlib.Path.open") as handle:
            handle.return_value.__enter__.return_value = output
            result = summarize(base, previous, "cpu", csv_path="history.csv")
        rows = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(len(rows), result["rows"])
        self.assertEqual(len({(r["种子"], r["台号从1起"], r["局号从1起"]) for r in rows}), len(rows))
        self.assertTrue(all((r["固定组终局"] == "答错") != (r["跨局组终局"] == "答错") for r in rows))
        self.assertTrue(all((r["跨局读数次数"] == "2") == (r["跨局组第三读后"] == "") for r in rows))
        self.assertEqual(result["matrix"], [[14988, 3, 37], [2, 303, 3], [593, 60, 2443]])
        self.assertEqual(result["fixedWrong"], previous["scores"][1]["answers"][1])
        self.assertEqual(result["bankWrong"], previous["scores"][3]["answers"][1])
        self.assertEqual(result["newWrong"] - result["removedWrong"], 58)
        self.assertEqual([g["net"] for g in result["byReads"]], [28, 0, 30])
        self.assertEqual([g["net"] for g in result["batches"]], [22, 17, 19])
        self.assertEqual(result["afterThree"], previous["afterThree"]["all"])
        check = result["sensitivity"]
        self.assertEqual(check["wrongFlagged"] + check["wrongLeft"], result["bankWrong"])
        self.assertEqual(check["wrongFlagged"] + check["rightFlagged"], check["flagged"])
        self.assertEqual(check["kept"] + check["flagged"], sum(previous["scores"][3]["answers"][:2]))
        self.assertEqual(check["newFlagged"], sum(r["跨局组终局"] == "答错" and
                         float(r["逐一略去读数后原结论的最低支持概率"]) <= .5 for r in rows))
        for groups in ("byReads", "batches"):
            self.assertEqual(sum(g["n"] for g in result[groups]), result["n"])
            total = torch.tensor([g["matrix"] for g in result[groups]]).sum(0)
            self.assertEqual(total.tolist(), result["matrix"])


if __name__ == "__main__":
    unittest.main()
