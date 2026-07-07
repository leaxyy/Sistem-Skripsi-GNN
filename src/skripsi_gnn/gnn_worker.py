"""CLI worker that imports PyTorch before Pandas-dependent modules."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import torch  # Must be first on this Windows environment.

SOURCE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE_ROOT))

import networkx as nx  # noqa: E402
import pandas as pd  # noqa: E402

from skripsi_gnn.gnn import train_graph_autoencoder  # noqa: E402


def main(directory: Path) -> None:
    nodes = pd.read_csv(directory / "nodes.csv")
    edges = pd.read_csv(directory / "edges.csv")
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))

    graph = nx.DiGraph()
    graph.add_nodes_from(nodes["account"].astype(str))
    for row in edges.itertuples(index=False):
        graph.add_edge(str(row.source), str(row.target), weight=float(row.weight))

    result = train_graph_autoencoder(graph, **config)
    result.embeddings.to_csv(directory / "embeddings.csv", index=False)
    (directory / "evaluation.json").write_text(
        json.dumps(result.evaluation, indent=2), encoding="utf-8"
    )
    (directory / "loss_history.json").write_text(
        json.dumps(result.loss_history), encoding="utf-8"
    )


if __name__ == "__main__":
    try:
        main(Path(sys.argv[1]))
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
