"""Graph construction, SNA metrics, ranking, and platform comparison."""

from __future__ import annotations

from collections import Counter
from typing import Any

import networkx as nx
import pandas as pd


def build_interaction_graph(
    posts: pd.DataFrame, interactions: pd.DataFrame
) -> nx.DiGraph:
    """Legacy actor-to-actor graph builder.

    Kept for the original sample pipeline. The main thesis app now uses
    reply_graph.prepare_reply_graph_dataset() for user->post reply edges.
    """
    graph = nx.DiGraph()

    if not posts.empty:
        grouped = posts.groupby("author", dropna=True)
        for author, rows in grouped:
            graph.add_node(
                author,
                post_count=int(len(rows)),
                like_count=float(rows["like_count"].sum()),
                reply_count=float(rows["reply_count"].sum()),
                repost_count=float(rows["repost_count"].sum()),
                node_type="user",
                username=author,
            )

    for row in interactions.itertuples(index=False):
        if not graph.has_node(row.source):
            graph.add_node(row.source, post_count=0, node_type="user", username=row.source)
        if not graph.has_node(row.target):
            graph.add_node(row.target, post_count=0, node_type="user", username=row.target)

        if graph.has_edge(row.source, row.target):
            edge = graph[row.source][row.target]
            edge["weight"] += 1
            edge["interaction_counts"][row.interaction_type] += 1
        else:
            graph.add_edge(
                row.source,
                row.target,
                weight=1,
                interaction_counts=Counter({row.interaction_type: 1}),
            )
    return graph


def analyze_graph(graph: nx.DiGraph) -> tuple[dict[str, Any], pd.DataFrame]:
    node_count = graph.number_of_nodes()
    edge_count = graph.number_of_edges()
    interaction_count = sum(
        int(data.get("interaction_count", data.get("weight", 1)))
        for _, _, data in graph.edges(data=True)
    )
    weighted_interaction_count = sum(
        int(data.get("weight", 1)) for _, _, data in graph.edges(data=True)
    )
    undirected = graph.to_undirected()

    if node_count:
        weak_components = list(nx.weakly_connected_components(graph))
        largest_component = max((len(component) for component in weak_components), default=0)
    else:
        weak_components = []
        largest_component = 0

    node_types = Counter(
        str(data.get("node_type", "unknown")) for _, data in graph.nodes(data=True)
    )
    direct_replies = sum(int(data.get("direct_replies", 0)) for _, _, data in graph.edges(data=True))
    nested_replies = sum(int(data.get("nested_replies", 0)) for _, _, data in graph.edges(data=True))

    summary = {
        "nodes": node_count,
        "user_nodes": int(node_types.get("user", 0)),
        "post_nodes": int(node_types.get("post", 0)),
        "edges": edge_count,
        "interactions": interaction_count,
        "weighted_interactions": weighted_interaction_count,
        "direct_replies": direct_replies,
        "nested_replies": nested_replies,
        "density": nx.density(graph) if node_count > 1 else 0.0,
        "average_clustering": (
            nx.average_clustering(undirected, weight="weight")
            if node_count > 1 and edge_count
            else 0.0
        ),
        "transitivity": nx.transitivity(undirected) if edge_count else 0.0,
        "reciprocity": float(nx.reciprocity(graph) or 0.0) if edge_count else 0.0,
        "weak_components": len(weak_components),
        "largest_component_ratio": largest_component / node_count if node_count else 0.0,
        "average_degree": (
            sum(dict(graph.degree()).values()) / node_count if node_count else 0.0
        ),
    }

    degree_centrality = nx.degree_centrality(graph) if node_count > 1 else {}
    in_degree_centrality = nx.in_degree_centrality(graph) if node_count > 1 else {}
    out_degree_centrality = nx.out_degree_centrality(graph) if node_count > 1 else {}
    summary["mean_degree_centrality"] = (
        sum(degree_centrality.values()) / len(degree_centrality)
        if degree_centrality
        else 0.0
    )
    summary["max_degree_centrality"] = (
        max(degree_centrality.values(), default=0.0)
    )
    actors = []
    for node in graph.nodes:
        node_data = graph.nodes[node]
        actors.append(
            {
                "account": node,
                "node_id": node,
                "node_type": node_data.get("node_type", "unknown"),
                "username": node_data.get("username", ""),
                "original_id": node_data.get("original_id", ""),
                "degree": int(graph.degree(node)),
                "weighted_degree": int(graph.degree(node, weight="weight")),
                "in_degree": int(graph.in_degree(node)),
                "out_degree": int(graph.out_degree(node)),
                "degree_centrality": degree_centrality.get(node, 0.0),
                "in_degree_centrality": in_degree_centrality.get(node, 0.0),
                "out_degree_centrality": out_degree_centrality.get(node, 0.0),
                "post_count": int(node_data.get("post_count", 0)),
                "like_count": node_data.get("like_count", 0),
                "reply_count": node_data.get("reply_count", 0),
                "repost_count": node_data.get("repost_count", 0),
                "quote_count": node_data.get("quote_count", 0),
                "view_count": node_data.get("view_count", 0),
            }
        )
    actors_frame = pd.DataFrame(actors)
    if not actors_frame.empty:
        actors_frame = actors_frame.sort_values(
            ["degree_centrality", "weighted_degree", "account"],
            ascending=[False, False, True],
        ).reset_index(drop=True)
    return summary, actors_frame


def compare_summaries(
    x_summary: dict[str, Any], threads_summary: dict[str, Any]
) -> pd.DataFrame:
    rows = []
    for metric in x_summary:
        x_value = x_summary[metric]
        threads_value = threads_summary.get(metric, 0)
        if isinstance(x_value, (int, float)) and isinstance(threads_value, (int, float)):
            difference = x_value - threads_value
        else:
            difference = ""
        rows.append(
            {
                "metric": metric,
                "x": x_value,
                "threads": threads_value,
                "difference_x_minus_threads": difference,
            }
        )
    return pd.DataFrame(rows)


def compare_research_objective(results: dict[str, Any]) -> pd.DataFrame:
    """Build the focused X-vs-Threads table used for research objective 3."""
    if "x" not in results or "threads" not in results:
        return pd.DataFrame()

    metric_specs = (
        ("Density", "summary", "density"),
        ("Average clustering coefficient", "summary", "average_clustering"),
        ("Mean degree centrality", "summary", "mean_degree_centrality"),
        ("Maximum degree centrality", "summary", "max_degree_centrality"),
        ("GNN AUC", "gnn", "auc"),
        ("GNN Average Precision", "gnn", "average_precision"),
    )

    def metric_value(platform: str, source: str, key: str):
        result = results[platform]
        if source == "summary":
            return float(result.get("summary", {}).get(key, 0.0))
        gnn_result = result.get("gnn")
        if gnn_result is None:
            return "Belum dilatih"
        return float(gnn_result.evaluation.get(key, 0.0))

    rows = []
    for label, source, key in metric_specs:
        x_value = metric_value("x", source, key)
        threads_value = metric_value("threads", source, key)
        raw_difference = (
            x_value - threads_value
            if isinstance(x_value, (int, float))
            and isinstance(threads_value, (int, float))
            else "-"
        )

        def display_value(value):
            return f"{value:.6f}" if isinstance(value, (int, float)) else value

        rows.append(
            {
                "Metrik": label,
                "X (Twitter)": display_value(x_value),
                "Threads": display_value(threads_value),
                "Selisih (X - Threads)": display_value(raw_difference),
            }
        )
    return pd.DataFrame(rows)
