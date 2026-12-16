"""Hand-computable fixtures for the independent evaluation API."""

import csv
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from framework.core import Protocol, compare, evaluate, read_predictions, write_predictions, write_report

TASK = Protocol("lines", "test", "classification", version="v2", labels=("line", "blank"))


def run(name, predictions, targets=None, protocol=TASK, **options):
    return evaluate(name, lambda x: x, predictions.items(), protocol=protocol,
                    targets=targets, **options)


class ComparisonTests(unittest.TestCase):
    def test_accuracy_rejects_invalid_categories_at_the_sample(self):
        for pred, truth in [
            (0.9, 1), (0, 0.01), (1.0000000000000002, 1), (2, 2), (1, -1),
            (True, 1), (0, False), ("line", 0), ("other", "line"), ([1], [1]),
        ]:
            with self.subTest(pred=pred, truth=truth), self.assertRaisesRegex(ValueError, "bad"):
                run("A", {"bad": pred}, {"bad": truth})
        with self.assertRaisesRegex(ValueError, "second"):
            run("A", dict(first=0, second="line"), dict(first=0, second="line"))
        with self.assertRaisesRegex(ValueError, "bad"):
            run("A", {"bad": True}, {"bad": True}, replace(TASK, labels=("x", "y", "z")))

    def test_discrete_class_encodings_and_custom_scores(self):
        self.assertEqual(run("A", {"x": "blank"}, {"x": "line"}).value, 0)
        self.assertEqual(run("B", {"x": -1}, {"x": -1.0}, replace(TASK, labels=())).value, 1)
        self.assertEqual(run("C", {"x": 0.9}).predictions["x"], 0.9)
        custom = run("D", {"x": 0.9}, {"x": 1}, replace(TASK, metric="thresholded"),
                     score=lambda p, t: int((p >= 0.5) == t))
        self.assertEqual(custom.value, 1)

    def test_boolean_and_numeric_truths_block_pairing(self):
        a = run("A", {"x": False}, {"x": True})
        b = run("B", {"x": 1}, {"x": 1.0})
        pair = compare([a, b], intersection=True)["pairs"][0]
        self.assertEqual(pair["scope"], "blocked")
        self.assertIn("x", pair["issues"][0])
        self.assertNotIn("delta", pair)

    def test_predictor_receives_only_inputs_before_scoring(self):
        calls = []

        def predict(value):
            calls.append(value)
            return int(value > 10)

        def error(pred, truth):
            calls.append((pred, truth))
            return abs(pred - truth)

        result = evaluate("A", predict, [("p", 14), ("q", 8)],
                          protocol=replace(TASK, metric="mae"),
                          targets={"q": 1, "p": 1}, score=error)
        self.assertEqual(calls, [14, 8, (1, 1), (0, 1)])
        self.assertEqual(result.value, 0.5)

    def test_pair_by_id_and_count_joint_outcomes(self):
        labels = dict(p=0, q=1, r=1, s=0, t=0)
        a = run("A", dict(p=0, q=1, r=0, s=1, t=1), labels)
        b = run("B", dict(t=0, s=1, r=1, q=0, p=0), labels)
        pair = compare([a, b])["pairs"][0]
        self.assertEqual(pair["scope"], "full")
        self.assertEqual(pair["outcomes"], dict(both_correct=1, baseline_only=1,
                                                candidate_only=2, both_wrong=1))
        self.assertEqual(pair["disagreements"], 3)
        self.assertAlmostEqual(pair["delta"], 0.2)
        self.assertEqual(pair["rows"][1]["id"], "q")
        self.assertEqual(pair["rows"][1]["delta"], -1)

    def test_common_subset_never_replaces_originals(self):
        a = run("A", dict(x=1, y=0, z=0), dict(x=1, y=1, z=1))
        b = run("B", dict(x=0, y=1), dict(x=1, y=1))
        c = run("C", dict(z=0, y=1), dict(z=1, y=1))
        full = compare([a, b, c])
        self.assertEqual(full["runs"][1]["missing_ids"], ["z"])
        for pair in full["pairs"]:
            self.assertEqual(pair["scope"], "blocked")
            self.assertNotIn("delta", pair)
        subset = compare([a, b, c], intersection=True)
        self.assertEqual(subset["runs"], full["runs"])
        self.assertEqual(subset["runs"][0]["value"], 1 / 3)
        for pair in subset["pairs"]:
            self.assertEqual(pair["scope"], "intersection")
            self.assertEqual(pair["count"], 1)
            self.assertEqual(pair["rows"][0]["id"], "y")
            self.assertEqual(pair["delta"], 1)

    def test_incompatible_runs_still_show_original_measurements(self):
        a = run("A", {"x": 1}, {"x": 0})
        others = [
            run("B", {"x": 1}, {"x": 1}),
            run("C", {"z": 0}, {"z": 0}),
            run("D", {"x": 0}, {"x": 0}, replace(TASK, aggregation="max"),
                aggregate=lambda predictions, targets: 1),
        ]
        for key, value in dict(dataset="d", version="v1", split="val", task="t",
                               threshold=0.3, labels=("blank", "line")).items():
            others.append(run(key, {"x": 0}, {"x": 0}, replace(TASK, **{key: value})))
        for other in others:
            with self.subTest(other=other.name):
                report = compare([a, other], intersection=True)
                self.assertEqual([r["value"] for r in report["runs"]], [0, 1])
                pair = report["pairs"][0]
                self.assertTrue(pair["issues"])
                self.assertFalse(pair["rows"])
                self.assertNotIn("delta", pair)

    def test_pooled_metric_recomputed_on_intersection(self):
        def correct(pred, truth):
            return sum(x == y for x, y in zip(pred, truth))

        def pooled(predictions, targets):
            hits = sum(correct(predictions[k], targets[k]) for k in targets)
            return hits / sum(map(len, targets.values()))

        def score(p, t):
            return correct(p, t) / len(t)

        task = Protocol("masks", "test", "segmentation", metric="pixel accuracy")
        options = dict(protocol=replace(task, aggregation="pooled"), score=score, aggregate=pooled)
        targets = dict(x=[1], y=[1, 1, 1, 1])
        left, right = dict(x=[0], y=[1, 1, 1, 1]), dict(y=[1, 0, 0, 0], x=[1])
        a = run("A", {**left, "z": [1]}, {**targets, "z": [1]}, **options)
        b = run("B", right, targets, **options)
        self.assertEqual(a.value, 5 / 6)
        pair = compare([a, b], intersection=True)["pairs"][0]
        self.assertEqual(pair["baseline_value"], 4 / 5)
        self.assertEqual(pair["delta"], -0.4)
        self.assertNotIn("outcomes", pair)

        # 同一批图改为逐图平均，排名反转。不能跨协议相减。
        c = run("C", left, targets, task, score=score)
        d = run("D", right, targets, task, score=score)
        self.assertEqual(compare([c, d])["pairs"][0]["delta"], 0.125)
        self.assertEqual(compare([b, c])["pairs"][0]["scope"], "blocked")

    def test_missing_labels_only_report_disagreement(self):
        a = run("A", {"x": [0.1], "y": [0.9]})
        b = run("B", {"y": [0.8], "x": [0.5]})
        pair = compare([a, b], disagreement=lambda x, y: abs(x[0] - y[0]) > 0.2)["pairs"][0]
        self.assertEqual(pair["disagreements"], 1)
        self.assertNotIn("delta", pair)
        self.assertNotIn("target", pair["rows"][0])
        self.assertNotIn("outcomes", pair)

    def test_invalid_ids_and_missing_targets(self):
        for inputs in [[], [("a", 0), ("a", 1)], [(" ", 0)], [(None, 1)]]:
            with self.assertRaises(ValueError):
                evaluate("A", int, inputs, protocol=TASK)
        for targets in [{}, {"b": 0}, {"a": 1, "b": 0}, {"a": None}]:
            with self.assertRaises(ValueError):
                run("A", {"a": 1}, targets)
        with self.assertRaises(ValueError):
            compare([run("A", {"x": 1})] * 2)

    def test_nonfinite_values_identify_stage(self):
        with self.assertRaisesRegex(ValueError, "prediction.*bad"):
            run("A", {"bad": [{"logit": float("nan")}]})
        with self.assertRaisesRegex(ValueError, "score.*bad"):
            run("A", {"bad": 1}, {"bad": 0}, replace(TASK, metric="loss"),
                score=lambda p, t: float("-inf"))
        with self.assertRaisesRegex(ValueError, "aggregate"):
            run("A", {"x": 1}, {"x": 0}, replace(TASK, aggregation="global"),
                aggregate=lambda p, t: float("nan"))
        with self.assertRaisesRegex(ValueError, "threshold"):
            replace(TASK, threshold=float("inf"))


class FileTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_cross_format_pairing_and_exclusive_report(self):
        csv_path = self.root / "scores.csv"
        csv_path.write_text("row_id,guess,label\n01,0,1\n1,1,1\n", encoding="utf-8")
        jsonl_path = self.root / "other.jsonl"
        jsonl_path.write_text('{"id":1,"prediction":1}\n{"id":"01","prediction":1}\n')
        a = read_predictions(csv_path, protocol=TASK, id_column="row_id",
                             prediction_column="guess", target_column="label")
        b = read_predictions(jsonl_path, protocol=TASK, targets=a.targets)
        report = compare([a, b])
        directory = write_report(report, self.root / "report")
        self.assertEqual(json.loads((directory / "report.json").read_text())["pairs"][0]["delta"], 0.5)
        with (directory / "differences.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["id"] for r in rows], ["01", "1"])
        self.assertEqual(rows[0]["outcome"], "candidate_only")
        with self.assertRaises(FileExistsError):
            write_report(report, directory)

    def test_csv_integral_numbers_match_json_integers_but_not_booleans(self):
        path = self.root / "numeric.csv"
        path.write_text("id,prediction,target\na,1.0,1.0\nb,1,0.0\n")
        a = read_predictions(path, protocol=TASK, target_column="target")
        self.assertIs(type(a.predictions["a"]), float)
        other = self.root / "other.jsonl"
        other.write_text('{"id":"a","prediction":1,"target":1}\n{"id":"b","prediction":0,"target":0}\n')
        b = read_predictions(other, protocol=TASK, target_column="target")
        self.assertEqual(compare([a, b])["pairs"][0]["delta"], 0.5)
        with self.assertRaisesRegex(ValueError, "'a'"):
            read_predictions(path, protocol=TASK, target_column="target", targets={"a": True, "b": 0})
        path.write_text("id,prediction,target\nbad,0.9,1\n")
        with self.assertRaisesRegex(ValueError, "bad"):
            read_predictions(path, protocol=TASK, target_column="target")

    def test_reload_with_saved_protocol(self):
        a = run("A", {"x": 0}, {"x": 1}, metadata={"weights": ["main.pt", "local.pt"]})
        path = write_predictions(a, self.root / "a.json")
        self.assertEqual(read_predictions(path), a)
        with self.assertRaises(FileExistsError):
            write_predictions(a, path)
        with self.assertRaises(ValueError):
            read_predictions(path, protocol=replace(TASK, version="other"))
        b = run("B", {"x": 0}, {"x": 1}, replace(TASK, metric="mae"),
                score=lambda p, t: abs(p - t))
        path = write_predictions(b, self.root / "b.json")
        with self.assertRaisesRegex(ValueError, "score"):
            read_predictions(path)
        self.assertEqual(read_predictions(path, score=lambda p, t: abs(p - t)).value, 1)

    def test_bad_external_data(self):
        path = self.root / "bad.csv"
        for source in ("id,prediction\na,0\na,1", "id,prediction\n,1", "id,prediction\nx,NaN",
                       "id,prediction\na,", "id,id,prediction\na,b,1", "id,other\na,1"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                path.write_text(source)
                read_predictions(path, protocol=TASK)
