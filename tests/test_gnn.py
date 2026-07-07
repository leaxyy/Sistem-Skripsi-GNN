from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skripsi_gnn.analysis import build_interaction_graph
from skripsi_gnn.gnn_service import (
    gnn_available,
    train_graph_autoencoder_isolated,
)
from skripsi_gnn.preprocessing import normalize_dataset


@unittest.skipUnless(gnn_available(), "PyTorch Geometric is not installed")
class GNNTest(unittest.TestCase):
    def test_graph_autoencoder_produces_embeddings(self):
        frame = pd.read_csv(ROOT / "data" / "sample_threads.csv")
        normalized = normalize_dataset(frame, "threads")
        graph = build_interaction_graph(
            normalized.posts, normalized.interactions
        )
        result = train_graph_autoencoder_isolated(
            graph, epochs=5, embedding_dim=4
        )

        self.assertEqual(len(result.embeddings), graph.number_of_nodes())
        self.assertIn("auc", result.evaluation)
        self.assertEqual(len(result.loss_history), 5)


if __name__ == "__main__":
    unittest.main()
