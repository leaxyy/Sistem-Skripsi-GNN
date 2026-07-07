"""Matplotlib visualizations for graph previews and GNN embeddings."""

from __future__ import annotations

import matplotlib

# Rendering dilakukan di server Streamlit dan saat membuat berkas ekspor.
# Backend noninteraktif mencegah Matplotlib mencoba membuka jendela GUI.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from matplotlib.lines import Line2D


def _top_weighted_nodes(graph: nx.DiGraph, limit: int) -> list:
    ranked = sorted(
        graph.degree(weight="weight"),
        key=lambda item: (item[1], str(item[0])),
        reverse=True,
    )
    return [node for node, _ in ranked[:limit]]


def _visible_graph(graph: nx.DiGraph, mode: str, max_nodes: int) -> nx.DiGraph:
    if not graph.number_of_nodes():
        return graph.copy()

    if mode == "largest_component":
        selected = max(nx.weakly_connected_components(graph), key=len)
        visible = graph.subgraph(selected).copy()
        if visible.number_of_nodes() > max_nodes:
            visible = visible.subgraph(_top_weighted_nodes(visible, max_nodes)).copy()
        return visible

    if mode == "top_nodes":
        if graph.number_of_nodes() <= max_nodes:
            return graph.copy()
        return graph.subgraph(_top_weighted_nodes(graph, max_nodes)).copy()

    raise ValueError("mode visualisasi harus 'largest_component' atau 'top_nodes'")


def _short_node_label(graph: nx.DiGraph, node) -> str:
    data = graph.nodes[node]
    if data.get("node_type") == "user":
        label = f"@{data.get('username') or str(node).split('_user_', 1)[-1]}"
    else:
        original_id = data.get("original_id") or str(node).split("_post_", 1)[-1]
        label = f"post:{original_id}"
    return label if len(label) <= 22 else f"{label[:19]}..."


def graph_figure(
    graph: nx.DiGraph,
    title: str,
    max_nodes: int = 150,
    seed: int = 42,
    mode: str = "largest_component",
):
    visible = _visible_graph(graph, mode=mode, max_nodes=max_nodes)
    mode_label = "komponen terbesar" if mode == "largest_component" else "node teratas"

    figure, axis = plt.subplots(figsize=(10, 7))
    figure.patch.set_facecolor("white")
    axis.set_facecolor("white")
    axis.set_title(
        f"{title}\n{mode_label.title()} · {visible.number_of_nodes()} node · "
        f"{visible.number_of_edges()} edge",
        fontsize=13,
        fontweight="semibold",
        pad=14,
    )
    axis.axis("off")
    if not visible.number_of_nodes():
        axis.text(0.5, 0.5, "Graf kosong", ha="center", va="center")
        return figure

    position = nx.spring_layout(
        visible,
        seed=seed,
        weight="weight",
        k=max(0.22, 1.7 / max(visible.number_of_nodes(), 1) ** 0.5),
        iterations=120,
    )
    degree = dict(visible.degree(weight="weight"))
    edge_widths = [
        0.5 + min(data.get("weight", 1), 8) * 0.18
        for _, _, data in visible.edges(data=True)
    ]
    nx.draw_networkx_edges(
        visible,
        position,
        width=edge_widths,
        edge_color="#94A3B8",
        alpha=0.36,
        arrows=True,
        arrowsize=9,
        connectionstyle="arc3,rad=0.035",
        ax=axis,
    )

    user_nodes = [
        node for node, data in visible.nodes(data=True)
        if data.get("node_type") == "user"
    ]
    post_nodes = [
        node for node, data in visible.nodes(data=True)
        if data.get("node_type") == "post"
    ]
    for nodes, color, shape in (
        (user_nodes, "#3B82F6", "o"),
        (post_nodes, "#F59E0B", "s"),
    ):
        if not nodes:
            continue
        sizes = [75 + 42 * degree[node] ** 0.72 for node in nodes]
        nx.draw_networkx_nodes(
            visible,
            position,
            nodelist=nodes,
            node_size=sizes,
            node_color=color,
            node_shape=shape,
            edgecolors="white",
            linewidths=0.8,
            alpha=0.9,
            ax=axis,
        )

    labels = {
        node: _short_node_label(visible, node)
        for node, _ in sorted(degree.items(), key=lambda item: item[1], reverse=True)[
            :8
        ]
    }
    nx.draw_networkx_labels(
        visible,
        position,
        labels=labels,
        font_size=7.5,
        font_color="#1E293B",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 0.5},
        ax=axis,
    )
    axis.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor="#3B82F6", markeredgecolor="white", markersize=9, label="User pembalas"),
            Line2D([0], [0], marker="s", color="none", markerfacecolor="#F59E0B", markeredgecolor="white", markersize=9, label="Post asal"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    figure.tight_layout()
    return figure


def embedding_figure(embeddings: pd.DataFrame, title: str):
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.scatter(
        embeddings["embedding_x"],
        embeddings["embedding_y"],
        c=embeddings["degree"],
        cmap="plasma",
        alpha=0.75,
        s=35,
    )
    axis.set_title(title)
    axis.set_xlabel("PCA 1")
    axis.set_ylabel("PCA 2")
    top = embeddings.nlargest(min(12, len(embeddings)), "degree")
    for row in top.itertuples(index=False):
        axis.annotate(row.account, (row.embedding_x, row.embedding_y), fontsize=8)
    figure.tight_layout()
    return figure
