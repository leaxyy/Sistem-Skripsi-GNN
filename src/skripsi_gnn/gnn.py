"""Unsupervised GCN Graph Autoencoder for node embeddings."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

try:
    import torch
    import torch.nn.functional as functional
    from torch_geometric.nn import GAE, GCNConv
except (ImportError, OSError):  # SNA can still run if the local runtime is unavailable.
    torch = None
    functional = None
    GAE = None
    GCNConv = None

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


@dataclass
class GNNResult:
    embeddings: pd.DataFrame
    evaluation: dict[str, float | int | str]
    loss_history: list[float]


if torch is not None:

    class GCNEncoder(torch.nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
            super().__init__()
            self.convolution_1 = GCNConv(input_dim, hidden_dim)
            self.convolution_2 = GCNConv(hidden_dim, output_dim)

        def forward(self, features, edge_index):
            hidden = self.convolution_1(features, edge_index)
            hidden = functional.relu(hidden)
            return self.convolution_2(hidden, edge_index)


def gnn_available() -> bool:
    return torch is not None and GAE is not None and GCNConv is not None


def _undirected_edges(graph: nx.DiGraph, node_to_index: dict[Any, int]):
    return sorted(
        {
            tuple(sorted((node_to_index[source], node_to_index[target])))
            for source, target in graph.edges()
            if source != target
        }
    )


def _edge_tensor(edges: list[tuple[int, int]], bidirectional: bool = False):
    if bidirectional:
        edges = edges + [(target, source) for source, target in edges]
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


def _negative_edges(
    node_count: int,
    positive_edges: set[tuple[int, int]],
    sample_count: int,
    generator: random.Random,
) -> list[tuple[int, int]]:
    negative: set[tuple[int, int]] = set()
    possible_count = node_count * (node_count - 1) // 2 - len(positive_edges)
    if possible_count < sample_count:
        raise ValueError("Graf terlalu padat untuk membuat sampel edge negatif.")

    max_attempts = max(sample_count * 100, 1000)
    attempts = 0
    while len(negative) < sample_count and attempts < max_attempts:
        source, target = generator.sample(range(node_count), 2)
        edge = tuple(sorted((source, target)))
        if edge not in positive_edges:
            negative.add(edge)
        attempts += 1
    if len(negative) < sample_count:
        raise ValueError("Gagal membuat edge negatif yang cukup.")
    return sorted(negative)


def _features_from_edges(node_count: int, edges: list[tuple[int, int]]):
    degree = np.zeros(node_count, dtype=np.float32)
    for source, target in edges:
        degree[source] += 1
        degree[target] += 1
    logged_degree = np.log1p(degree)
    standard_deviation = float(logged_degree.std())
    if standard_deviation:
        logged_degree = (logged_degree - logged_degree.mean()) / standard_deviation
    features = np.column_stack((np.ones(node_count, dtype=np.float32), logged_degree))
    return torch.tensor(features, dtype=torch.float32)


def _fit_model(
    features,
    edge_index,
    epochs: int,
    hidden_dim: int,
    embedding_dim: int,
    learning_rate: float,
    device,
):
    model = GAE(GCNEncoder(features.shape[1], hidden_dim, embedding_dim)).to(device)
    features = features.to(device)
    edge_index = edge_index.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history: list[float] = []

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        latent = model.encode(features, edge_index)
        loss = model.recon_loss(latent, edge_index)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().cpu()))
    model.eval()
    return model, features, edge_index, history


def train_graph_autoencoder(
    graph: nx.DiGraph,
    epochs: int = 200,
    hidden_dim: int = 32,
    embedding_dim: int = 16,
    learning_rate: float = 0.01,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> GNNResult:
    """Evaluate link reconstruction, then refit on all edges for embeddings."""

    if not gnn_available():
        raise RuntimeError(
            "PyTorch dan PyTorch Geometric belum terpasang. "
            "Jalankan: python -m pip install -r requirements.txt"
        )
    if graph.number_of_nodes() < 3:
        raise ValueError("GNN memerlukan setidaknya 3 node.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    nodes = sorted(graph.nodes(), key=str)
    node_to_index = {node: index for index, node in enumerate(nodes)}
    positive_edges = _undirected_edges(graph, node_to_index)
    if len(positive_edges) < 5:
        raise ValueError("GNN memerlukan setidaknya 5 edge unik non-self-loop.")

    generator = random.Random(seed)
    shuffled_edges = positive_edges.copy()
    generator.shuffle(shuffled_edges)
    test_count = max(1, round(len(shuffled_edges) * test_ratio))
    test_count = min(test_count, len(shuffled_edges) - 2)
    test_edges = shuffled_edges[:test_count]
    train_edges = shuffled_edges[test_count:]
    negative_test_edges = _negative_edges(
        len(nodes), set(positive_edges), len(test_edges), generator
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_features = _features_from_edges(len(nodes), train_edges)
    train_edge_index = _edge_tensor(train_edges, bidirectional=True)
    evaluation_model, train_features, train_edge_index, evaluation_history = _fit_model(
        train_features,
        train_edge_index,
        epochs,
        hidden_dim,
        embedding_dim,
        learning_rate,
        device,
    )

    with torch.no_grad():
        train_latent = evaluation_model.encode(train_features, train_edge_index)
        auc, average_precision = evaluation_model.test(
            train_latent,
            _edge_tensor(test_edges).to(device),
            _edge_tensor(negative_test_edges).to(device),
        )

    full_features = _features_from_edges(len(nodes), positive_edges)
    full_edge_index = _edge_tensor(positive_edges, bidirectional=True)
    final_model, full_features, full_edge_index, final_history = _fit_model(
        full_features,
        full_edge_index,
        epochs,
        hidden_dim,
        embedding_dim,
        learning_rate,
        device,
    )
    with torch.no_grad():
        embedding_array = (
            final_model.encode(full_features, full_edge_index).detach().cpu().numpy()
        )

    if len(nodes) >= 2:
        projection = PCA(n_components=2, random_state=seed).fit_transform(embedding_array)
    else:
        projection = np.zeros((len(nodes), 2))

    embeddings = pd.DataFrame(
        embedding_array,
        columns=[f"embedding_{index + 1}" for index in range(embedding_dim)],
    )
    embeddings.insert(0, "account", nodes)
    embeddings["embedding_x"] = projection[:, 0]
    embeddings["embedding_y"] = projection[:, 1]
    embeddings["degree"] = [graph.degree(node, weight="weight") for node in nodes]

    evaluation = {
        "auc": float(auc),
        "average_precision": float(average_precision),
        "evaluation_final_loss": evaluation_history[-1],
        "full_graph_final_loss": final_history[-1],
        "train_edges": len(train_edges),
        "test_edges": len(test_edges),
        "nodes": len(nodes),
        "device": str(device),
        "epochs": epochs,
    }
    return GNNResult(
        embeddings=embeddings,
        evaluation=evaluation,
        loss_history=final_history,
    )
