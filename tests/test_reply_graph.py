from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skripsi_gnn.analysis import analyze_graph, compare_research_objective
from skripsi_gnn.reply_graph import normalize_reply_edges, prepare_reply_graph_dataset


class ReplyGraphTest(unittest.TestCase):
    def test_normalized_x_edges_build_user_to_post_graph(self):
        frame = pd.DataFrame(
            [
                {
                    "platform": "X",
                    "source": "x_user_andi",
                    "target": "x_post_tw001",
                    "relation": "reply",
                    "edge_id": "x_reply_r001",
                    "reply_id": "r001",
                    "source_post_id": "tw001",
                    "in_reply_to_id": "tw001",
                    "is_direct_reply_to_source": True,
                },
                {
                    "reply_username": "budi",
                    "source_post_id": "tw001",
                    "reply_id": "r002",
                    "inReplyToId": "r001",
                },
            ]
        )
        dataset = prepare_reply_graph_dataset(frame, "x")
        self.assertEqual(len(dataset.edges), 2)
        self.assertIn("x_user_andi", set(dataset.nodes["node_id"]))
        self.assertIn("x_user_budi", set(dataset.nodes["node_id"]))
        self.assertIn("x_post_tw001", set(dataset.nodes["node_id"]))
        self.assertEqual(dataset.report["direct_replies"], 1)
        self.assertEqual(dataset.report["nested_replies"], 1)

        summary, top_nodes = analyze_graph(dataset.graph)
        self.assertEqual(summary["user_nodes"], 2)
        self.assertEqual(summary["post_nodes"], 1)
        self.assertEqual(summary["interactions"], 2)
        self.assertGreater(summary["mean_degree_centrality"], 0)
        self.assertGreater(summary["max_degree_centrality"], 0)
        self.assertFalse(top_nodes.empty)

        comparison = compare_research_objective(
            {
                "x": {"summary": summary, "gnn": None},
                "threads": {"summary": summary, "gnn": None},
            }
        )
        self.assertEqual(len(comparison), 6)
        self.assertEqual(
            comparison.loc[comparison["Metrik"] == "GNN AUC", "X (Twitter)"].iloc[0],
            "Belum dilatih",
        )

    def test_threads_aliases_are_supported(self):
        frame = pd.DataFrame(
            [
                {
                    "username": "akun_a",
                    "commentId": "c001",
                    "sourceThreadId": "th001",
                    "parentId": "th001",
                }
            ]
        )
        edges, report = normalize_reply_edges(frame, "threads")
        self.assertEqual(len(edges), 1)
        self.assertEqual(edges.iloc[0]["source"], "threads_user_akun_a")
        self.assertEqual(edges.iloc[0]["target"], "threads_post_th001")
        self.assertEqual(report["direct_replies"], 1)

    def test_raw_post_metrics_and_edge_weight_are_preserved(self):
        edges = pd.DataFrame(
            [
                {
                    "source": "andi",
                    "target": "tw001",
                    "relation": "reply",
                    "edge_id": "reply-1",
                    "source_post_id": "tw001",
                    "weight": 3,
                }
            ]
        )
        raw_posts = pd.DataFrame(
            [
                {
                    "id": "tw001",
                    "text": "Postingan penelitian",
                    "likeCount": 25,
                    "replyCount": 7,
                    "retweetCount": 4,
                    "quoteCount": 2,
                    "viewCount": 900,
                }
            ]
        )

        dataset = prepare_reply_graph_dataset(edges, "x", raw_posts=raw_posts)
        post = dataset.nodes.loc[dataset.nodes["node_type"] == "post"].iloc[0]

        self.assertEqual(dataset.edges.iloc[0]["weight"], 3)
        self.assertEqual(post["like_count"], 25)
        self.assertEqual(post["reply_count"], 7)
        self.assertEqual(post["repost_count"], 4)
        self.assertEqual(post["quote_count"], 2)
        self.assertEqual(post["view_count"], 900)


if __name__ == "__main__":
    unittest.main()
