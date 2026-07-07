from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skripsi_gnn.analysis import analyze_graph, build_interaction_graph
from skripsi_gnn.preprocessing import normalize_dataset


class PipelineTest(unittest.TestCase):
    def test_x_sample_normalization_and_graph(self):
        frame = pd.read_csv(ROOT / "data" / "sample_x.csv")
        normalized = normalize_dataset(frame, "x")

        self.assertEqual(len(normalized.posts), 10)
        self.assertGreaterEqual(len(normalized.interactions), 10)
        self.assertSetEqual(
            set(normalized.interactions["interaction_type"]),
            {"mention", "reply", "repost"},
        )

        graph = build_interaction_graph(
            normalized.posts, normalized.interactions
        )
        summary, actors = analyze_graph(graph)
        self.assertEqual(summary["nodes"], 5)
        self.assertGreater(summary["density"], 0)
        self.assertFalse(actors.empty)
        self.assertEqual(actors.iloc[0]["account"], "andi")

    def test_keyword_filter_and_generated_post_id(self):
        frame = pd.DataFrame(
            [
                {
                    "username": "user_a",
                    "text": "isu radikalisme untuk @user_b",
                    "mentions": '["user_b"]',
                },
                {
                    "username": "user_c",
                    "text": "topik yang tidak sesuai",
                },
            ]
        )
        normalized = normalize_dataset(frame, "threads")
        self.assertEqual(len(normalized.posts), 1)
        self.assertTrue(normalized.posts.iloc[0]["post_id"].startswith("generated-"))
        self.assertEqual(len(normalized.interactions), 1)

    def test_aggregate_counts_do_not_create_edges(self):
        frame = pd.DataFrame(
            [
                {
                    "id": "only-counts",
                    "username": "user_a",
                    "text": "radikalisme",
                    "replyCount": 100,
                    "retweetCount": 50,
                }
            ]
        )
        normalized = normalize_dataset(frame, "x")
        self.assertTrue(normalized.interactions.empty)


if __name__ == "__main__":
    unittest.main()
