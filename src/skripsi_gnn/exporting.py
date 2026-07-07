"""Build a downloadable ZIP containing analysis outputs."""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any

import pandas as pd

from .visualization import graph_figure
from .analysis import compare_research_objective
import matplotlib.pyplot as plt


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8-sig")


def _graph_png_bytes(graph, title: str, mode: str) -> bytes:
    figure = graph_figure(graph, title, mode=mode)
    output = io.BytesIO()
    try:
        figure.savefig(
            output,
            format="png",
            dpi=180,
            bbox_inches="tight",
            facecolor="white",
        )
        return output.getvalue()
    finally:
        plt.close(figure)


def build_result_zip(results: dict[str, dict[str, Any]]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        comparison = results.get("comparison")
        if isinstance(comparison, pd.DataFrame):
            archive.writestr("comparison_metrics.csv", _csv_bytes(comparison))

        objective_comparison = compare_research_objective(results)
        if not objective_comparison.empty:
            archive.writestr(
                "research_objective_3_comparison.csv",
                _csv_bytes(objective_comparison),
            )

        for platform in ("x", "threads"):
            if platform not in results:
                continue
            result = results[platform]

            if "nodes" in result and "edges" in result:
                archive.writestr(f"{platform}/nodes.csv", _csv_bytes(result["nodes"]))
                archive.writestr(f"{platform}/edges.csv", _csv_bytes(result["edges"]))
                archive.writestr(f"{platform}/top_nodes.csv", _csv_bytes(result["actors"]))
                archive.writestr(f"{platform}/summary.json", json.dumps(result["summary"], indent=2))
                archive.writestr(f"{platform}/preprocessing_report.json", json.dumps(result.get("report", {}), indent=2))
            elif "normalized" in result:
                archive.writestr(
                    f"{platform}/normalized_posts.csv",
                    _csv_bytes(result["normalized"].posts),
                )
                archive.writestr(
                    f"{platform}/interactions.csv",
                    _csv_bytes(result["normalized"].interactions),
                )
                archive.writestr(f"{platform}/top_actors.csv", _csv_bytes(result["actors"]))
                archive.writestr(f"{platform}/summary.json", json.dumps(result["summary"], indent=2))

            graph = result.get("graph")
            if graph is not None:
                platform_label = "X (Twitter)" if platform == "x" else "Threads"
                archive.writestr(
                    f"{platform}/network_largest_component.png",
                    _graph_png_bytes(
                        graph,
                        f"Jaringan Reply {platform_label}",
                        mode="largest_component",
                    ),
                )
                archive.writestr(
                    f"{platform}/network_top_150_nodes.png",
                    _graph_png_bytes(
                        graph,
                        f"Jaringan Reply {platform_label}",
                        mode="top_nodes",
                    ),
                )

            gnn_result = result.get("gnn")
            if gnn_result is not None:
                archive.writestr(
                    f"{platform}/gnn_embeddings.csv",
                    _csv_bytes(gnn_result.embeddings),
                )
                archive.writestr(
                    f"{platform}/gnn_evaluation.json",
                    json.dumps(gnn_result.evaluation, indent=2),
                )
    return buffer.getvalue()
