from __future__ import annotations

import io
import sys
import unittest
import zipfile
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skripsi_gnn.exporting import build_result_zip


class ExportingTests(unittest.TestCase):
    def test_zip_contains_both_network_graph_images(self):
        graph = nx.DiGraph()
        graph.add_node("x_user_1", node_type="user", username="user1")
        graph.add_node("x_post_1", node_type="post", original_id="1")
        graph.add_edge("x_user_1", "x_post_1", weight=2)

        archive_bytes = build_result_zip({"x": {"graph": graph}})

        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            self.assertIsNone(archive.testzip())
            for name in (
                "x/network_largest_component.png",
                "x/network_top_150_nodes.png",
            ):
                self.assertIn(name, archive.namelist())
                self.assertTrue(archive.read(name).startswith(b"\x89PNG\r\n\x1a\n"))

    def test_zip_contains_research_objective_comparison(self):
        summary = {
            "density": 0.25,
            "average_clustering": 0.1,
            "mean_degree_centrality": 0.2,
            "max_degree_centrality": 0.5,
        }
        archive_bytes = build_result_zip(
            {
                "x": {"summary": summary, "gnn": None},
                "threads": {"summary": summary, "gnn": None},
            }
        )

        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            self.assertIn("research_objective_3_comparison.csv", archive.namelist())
            content = archive.read("research_objective_3_comparison.csv").decode("utf-8-sig")
            self.assertIn("Average clustering coefficient", content)
            self.assertIn("Belum dilatih", content)


if __name__ == "__main__":
    unittest.main()
