import tempfile
import unittest
from pathlib import Path

from tools.controller_assay import counts, summarize


class ControllerAssayTests(unittest.TestCase):
    def test_weighted_rotations(self):
        trials = []
        for r in range(8):
            start = [1 + (i ^ r) for i in range(8)]
            end = start.copy()
            end[0] *= 2
            trials.append((start, end, 128))
        result = summarize(trials)
        self.assertEqual(result["founders"], 36)
        self.assertEqual(result["change_pct"], [100.0] + [0.0] * 7)
        with self.assertRaises(ValueError):
            summarize([trials[0]] * 8)

    def test_extinction_and_truncated_output(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.csv"
            header = "elapsed,tile,arm,living,originals,represented\n"
            initial = "".join(f"0,0,{i},1,1,1\n" for i in range(8))
            path.write_text(header + initial + "32,0,0,0,0,0\n")
            self.assertIsNone(summarize([counts(path, 128)] * 8)["change_pct"])
            path.write_text(header + initial + "32,0,0,1,1,1\n")
            with self.assertRaises(ValueError):
                counts(path, 128)
