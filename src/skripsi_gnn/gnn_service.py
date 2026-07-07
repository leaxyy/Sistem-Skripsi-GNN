"""Run the PyTorch GNN worker in an isolated cross-platform process."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import pandas as pd


@dataclass
class GNNResult:
    embeddings: pd.DataFrame
    evaluation: dict
    loss_history: list[float]


def gnn_available() -> bool:
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("torch_geometric") is not None
    )


def train_graph_autoencoder_isolated(
    graph: nx.DiGraph,
    epochs: int = 200,
    hidden_dim: int = 32,
    embedding_dim: int = 16,
    learning_rate: float = 0.01,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> GNNResult:
    worker = Path(__file__).with_name("gnn_worker.py")
    with tempfile.TemporaryDirectory(prefix="skripsi_gnn_") as temporary:
        directory = Path(temporary)
        pd.DataFrame({"account": list(graph.nodes())}).to_csv(
            directory / "nodes.csv", index=False
        )
        pd.DataFrame(
            [
                {
                    "source": source,
                    "target": target,
                    "weight": data.get("weight", 1),
                }
                for source, target, data in graph.edges(data=True)
            ],
            columns=["source", "target", "weight"],
        ).to_csv(directory / "edges.csv", index=False)
        config = {
            "epochs": epochs,
            "hidden_dim": hidden_dim,
            "embedding_dim": embedding_dim,
            "learning_rate": learning_rate,
            "test_ratio": test_ratio,
            "seed": seed,
        }
        (directory / "config.json").write_text(
            json.dumps(config), encoding="utf-8"
        )

        completed = subprocess.run(
            [sys.executable, str(worker), str(directory)],
            capture_output=True,
            text=True,
            timeout=max(300, epochs * 3),
            check=False,
        )
        if completed.returncode:
            message = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(f"Worker GNN gagal: {message}")

        embeddings = pd.read_csv(directory / "embeddings.csv")
        evaluation = json.loads(
            (directory / "evaluation.json").read_text(encoding="utf-8")
        )
        loss_history = json.loads(
            (directory / "loss_history.json").read_text(encoding="utf-8")
        )
        return GNNResult(
            embeddings=embeddings,
            evaluation=evaluation,
            loss_history=loss_history,
        )
