import unittest
from dataclasses import replace
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from examples.segmentation import A, B, aggregate, run, score
from framework.api import compare, read_predictions, write_predictions


class SegmentationTest(unittest.TestCase):
    def test_reversed_order_and_ranking(self):
        a, b = run("A", A), run("B", B)
        self.assertEqual(a.scores, {"small": 1, "large": 2 / 5})
        self.assertEqual(b.scores, {"small": 0, "large": 1})
        self.assertAlmostEqual(mean(b.scores.values()) - mean(a.scores.values()), -0.2)
        self.assertEqual((a.value, b.value), (4 / 7, 8 / 9))
        pair = compare([a, b])["pairs"][0]
        self.assertEqual(pair["disagreements"], 2)
        self.assertAlmostEqual(pair["delta"], 20 / 63)

    def test_empty_foreground_and_invalid_masks(self):
        self.assertEqual(score([0], [0]), 0)
        self.assertEqual(aggregate({"x": [0]}, {"x": [0]}), 0)
        for bad in ([], [[1]], [1, 0], [2], [True], [1.0]):
            with self.subTest(mask=bad), self.assertRaises(ValueError):
                score(bad, [1])

    def test_protocol_mismatch(self):
        a, b = run("A", A), run("B", B)
        other = replace(b, protocol=replace(b.protocol, split="validation"))
        self.assertEqual(compare([a, other])["pairs"][0]["scope"], "blocked")

    def test_reload(self):
        a = run("A", A)
        with TemporaryDirectory() as folder:
            path = write_predictions(a, Path(folder) / "a.json")
            restored = read_predictions(path, score=score, aggregate=aggregate)
        self.assertEqual(restored, a)
