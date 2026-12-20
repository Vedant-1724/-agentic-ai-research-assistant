"""Offline verification of the frozen benchmark contracts and search fixtures."""
import copy
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from src.evaluation.dataset import (
    BENCHMARK, CORPUS, FIXTURES, COUNTS, Benchmark, calculate_gold,
    canonical_sha256, load_benchmark, read_json,
)
from src.evaluation.fixtures import FixtureCatalog, load_fixtures, search_fixture


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.source = read_json(BENCHMARK)
        self.catalog = load_fixtures()

    def changed(self, data, fixtures=None, corpus=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / n for n in ("benchmark.json", "fixtures.json", "corpus.json")]
            for p, value in zip(paths, [data, fixtures if fixtures is not None else read_json(FIXTURES),
                                       corpus if corpus is not None else read_json(CORPUS)]):
                p.write_text(json.dumps(value), encoding="utf-8")
            return load_benchmark(*paths)

    def test_inventory(self):
        benchmark = load_benchmark()
        self.assertEqual(len(benchmark.cases), 30)
        self.assertEqual(Counter(c.category for c in benchmark.cases), COUNTS)
        self.assertEqual(sum(c.expected.numeric is not None for c in benchmark.cases), 15)

    def test_duplicate_ids_rejected(self):
        self.source["cases"][1]["case_id"] = self.source["cases"][0]["case_id"]
        with self.assertRaises(ValidationError):
            Benchmark.model_validate(self.source)

    def test_duplicate_questions_rejected(self):
        self.source["cases"][1]["query"] = self.source["cases"][0]["query"].upper()
        with self.assertRaises(ValidationError):
            Benchmark.model_validate(self.source)

    def test_required_forbidden_overlap_rejected(self):
        self.source["cases"][0]["expected"]["forbidden_tools"].append("retrieve_documents")
        with self.assertRaises(ValidationError):
            Benchmark.model_validate(self.source)

    def test_multi_step_requires_two_tools(self):
        case = next(c for c in self.source["cases"] if c["category"] == "multi_step")
        case["expected"]["tool_stages"] = [[{"name": "retrieve_documents"}]]
        case["expected"]["numeric"] = None
        with self.assertRaises(ValidationError):
            Benchmark.model_validate(self.source)

    def test_bad_document_id(self):
        self.source["cases"][0]["expected"]["document_ids"] = ["missing"]
        with self.assertRaisesRegex(ValueError, "Unknown expected document"):
            self.changed(self.source)

    def test_bad_fixture_source(self):
        case = next(c for c in self.source["cases"] if c["category"] == "web")
        case["expected"]["source_urls"] = ["https://missing.example/record"]
        with self.assertRaisesRegex(ValueError, "Expected source absent"):
            self.changed(self.source)

    def test_bad_gold_value(self):
        case = next(c for c in self.source["cases"] if c["category"] == "calculator")
        case["expected"]["numeric"]["value"] += 1
        with self.assertRaisesRegex(ValueError, "Gold calculation mismatch"):
            self.changed(self.source)

    def test_corpus_fingerprint(self):
        corpus = read_json(CORPUS)
        corpus["documents"][0]["text"] += " altered"
        with self.assertRaisesRegex(ValueError, "corpus fingerprint"):
            self.changed(self.source, corpus=corpus)

    def test_fixture_fingerprint(self):
        catalog = read_json(FIXTURES)
        catalog["groups"][0]["results"][0]["content"] += " altered"
        with self.assertRaisesRegex(ValueError, "fixture fingerprint"):
            self.changed(self.source, fixtures=catalog)

    def test_canonical_hash_stable(self):
        original = {"b": 1, "a": ["x"]}
        reordered = {"a": ["x"], "b": 1}
        self.assertEqual(canonical_sha256(original), canonical_sha256(reordered))

    def test_gold_expression_restrictions(self):
        self.assertEqual(calculate_gold("(2**12+5**3)/7"), 603)
        for expression in ["open('secret')", "2**100000", "[1,2]", "True"]:
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                calculate_gold(expression)

    def test_fixture_lookup(self):
        result = search_fixture("ATLASFIXTURE stable release", catalog=self.catalog)
        self.assertEqual(result["result_count"], 1)
        self.assertIn("4.2", result["results"][0]["content"])
        self.assertEqual(result, search_fixture("ATLASFIXTURE stable release", catalog=self.catalog))

    def test_fixture_empty_and_unknown(self):
        for query in ("EmptyFixture release date", "unrecognised benchmark name"):
            result = search_fixture(query, catalog=self.catalog)
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["results"], [])

    def test_fixture_limit_and_order(self):
        result = search_fixture("ConflictFixture", 1, catalog=self.catalog)
        self.assertEqual(result["result_count"], 1)
        self.assertTrue(result["results"][0]["url"].endswith("report-a"))
        self.assertEqual(search_fixture("ConflictFixture", 2, catalog=self.catalog)["result_count"], 2)

    def test_fixture_input_validation(self):
        for query, limit in [("", 5), ("q"*401, 5), ("AtlasFixture", 0), ("AtlasFixture", True)]:
            self.assertEqual(search_fixture(query, limit, catalog=self.catalog)["status"], "error")

    def test_duplicate_fixture_keys(self):
        raw = read_json(FIXTURES)
        raw["groups"].append(copy.deepcopy(raw["groups"][0]))
        with self.assertRaises(ValidationError):
            FixtureCatalog.model_validate(raw)


if __name__ == "__main__":
    unittest.main()
