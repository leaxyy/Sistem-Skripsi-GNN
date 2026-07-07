"""Reply-edge graph adapter for balanced X vs Threads comparison.

The main research graph is built from explicit reply edges:

    user pembalas -> post asal

This keeps X and Threads comparable because both platforms use the same
interaction type: reply/comment.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

import networkx as nx
import pandas as pd


NODE_COLUMNS = [
    "node_id",
    "platform",
    "node_type",
    "original_id",
    "username",
    "text",
    "created_at",
    "url",
    "like_count",
    "reply_count",
    "repost_count",
    "quote_count",
    "view_count",
]

REPLY_EDGE_COLUMNS = [
    "platform",
    "source",
    "target",
    "relation",
    "edge_id",
    "created_at",
    "weight",
    "source_post_id",
    "interaction_id",
    "in_reply_to_id",
    "is_direct_reply_to_source",
]


@dataclass
class ReplyGraphDataset:
    nodes: pd.DataFrame
    edges: pd.DataFrame
    graph: nx.DiGraph
    report: dict[str, Any]


def _token(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip() or value.strip().lower() in {"nan", "none", "null", "nat"}
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _candidate_column(frame: pd.DataFrame, aliases: list[str]) -> str | None:
    lookup = {_token(column): column for column in frame.columns}
    for alias in aliases:
        column = lookup.get(_token(alias))
        if column is not None:
            return column
    return None


def _coalesce(frame: pd.DataFrame, aliases: list[str], default: Any = "") -> pd.Series:
    result = pd.Series([None] * len(frame), index=frame.index, dtype="object")
    lookup = {_token(column): column for column in frame.columns}
    for alias in aliases:
        column = lookup.get(_token(alias))
        if column is None:
            continue
        source = frame[column]
        mask = result.map(_is_missing) & ~source.map(_is_missing)
        result.loc[mask] = source.loc[mask]
    return result.map(lambda value: default if _is_missing(value) else value)


def _clean_id(value: Any) -> str:
    if _is_missing(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text


def _clean_username(value: Any) -> str:
    text = _clean_id(value).strip()
    if not text:
        return ""
    text = text.split("/")[-1]
    text = text.lstrip("@").strip().lower()
    return re.sub(r"[^a-z0-9_.-]", "_", text)


def _platform_prefix(platform: str) -> str:
    platform = platform.strip().lower()
    if platform not in {"x", "threads"}:
        raise ValueError("platform harus 'x' atau 'threads'")
    return platform


def _ensure_user_node(value: Any, platform: str) -> str:
    text = _clean_id(value)
    prefix = _platform_prefix(platform)
    if not text:
        return ""
    if text.startswith(f"{prefix}_user_"):
        return text
    if "_user_" in text:
        return f"{prefix}_user_{text.split('_user_', 1)[1]}"
    return f"{prefix}_user_{_clean_username(text)}"


def _ensure_post_node(value: Any, platform: str) -> str:
    text = _clean_id(value)
    prefix = _platform_prefix(platform)
    if not text:
        return ""
    if text.startswith(f"{prefix}_post_"):
        return text
    if "_post_" in text:
        return f"{prefix}_post_{text.split('_post_', 1)[1]}"
    return f"{prefix}_post_{text}"


def _post_id_from_node(node_id: Any, platform: str) -> str:
    text = _clean_id(node_id)
    prefix = f"{_platform_prefix(platform)}_post_"
    if text.startswith(prefix):
        return text[len(prefix):]
    if "_post_" in text:
        return text.split("_post_", 1)[1]
    return text


def _username_from_node(node_id: Any, platform: str) -> str:
    text = _clean_id(node_id)
    prefix = f"{_platform_prefix(platform)}_user_"
    if text.startswith(prefix):
        return text[len(prefix):]
    if "_user_" in text:
        return text.split("_user_", 1)[1]
    return text


def _to_weight(value: Any) -> int:
    if _is_missing(value):
        return 1
    try:
        return max(int(float(str(value).replace(",", "").strip())), 1)
    except ValueError:
        return 1


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "y", "direct"}


def _stable_edge_id(platform: str, source: str, target: str, interaction_id: str, index: Any) -> str:
    if interaction_id:
        return f"{platform}_reply_{interaction_id}"
    raw = f"{platform}|{source}|{target}|{index}".encode("utf-8")
    return f"{platform}_reply_generated_{hashlib.sha1(raw).hexdigest()[:16]}"


def normalize_reply_edges(frame: pd.DataFrame, platform: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalize Xquik/Threads reply exports into canonical user->post edges.

    Supported inputs:
    - already-normalized edge file with columns source, target, edge_id, etc.;
    - reply detail file with reply_username/source_post_id/reply_id;
    - future Threads scraper output using username/commentId/sourceThreadUrl aliases.
    """

    platform = _platform_prefix(platform)
    if frame is None or frame.empty:
        empty = pd.DataFrame(columns=REPLY_EDGE_COLUMNS)
        return empty, {
            "platform": platform,
            "input_rows": 0,
            "valid_edges": 0,
            "invalid_rows_removed": 0,
            "duplicate_edges_removed": 0,
        }

    working = frame.copy()
    input_rows = len(working)

    source_raw = _coalesce(
        working,
        [
            "source",
            "source_node",
            "reply_username",
            "replyUsername",
            "reply_user_username",
            "authorUsername",
            "author/username",
            "username",
            "screen_name",
            "userName",
        ],
    )
    target_raw = _coalesce(working, ["target", "target_node"])
    source_post_id = _coalesce(
        working,
        [
            "source_post_id",
            "sourcePostId",
            "sourceTweetId",
            "sourceThreadId",
            "sourcePostCode",
            "conversationId",
            "parentPostId",
            "thread_id",
            "Thread Code",
            "Thread URL",
        ],
    ).map(_clean_id)

    # If target is missing but source_post_id exists, build the post target.
    target = []
    for raw_target, post_id in zip(target_raw, source_post_id):
        if not _is_missing(raw_target):
            target.append(_ensure_post_node(raw_target, platform))
        else:
            target.append(_ensure_post_node(post_id, platform))
    target = pd.Series(target, index=working.index, dtype="object")

    # If source_post_id is missing but target is a post node, recover it.
    source_post_id = pd.Series(
        [post_id or _post_id_from_node(node, platform) for post_id, node in zip(source_post_id, target)],
        index=working.index,
        dtype="object",
    )

    source = source_raw.map(lambda value: _ensure_user_node(value, platform))
    relation = _coalesce(working, ["relation", "interaction_type", "type"], default="reply")
    relation = relation.map(lambda value: str(value).strip().lower() if not _is_missing(value) else "reply")
    relation = relation.replace({"comment": "reply", "comments": "reply", "replies": "reply"})

    interaction_id = _coalesce(
        working,
        [
            "interaction_id",
            "reply_id",
            "replyId",
            "commentId",
            "comment_id",
            "id",
            "tweet_id",
            "postId",
        ],
    ).map(_clean_id)
    edge_id_raw = _coalesce(working, ["edge_id", "edgeId"])

    created_raw = _coalesce(
        working,
        [
            "created_at",
            "createdAt",
            "reply_created_at",
            "replyCreatedAt",
            "timestamp",
            "postedAt",
            "date",
        ],
    )
    created_at = pd.to_datetime(created_raw, errors="coerce", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S%z")
    created_at = created_at.fillna("")

    in_reply_to_id = _coalesce(
        working,
        ["in_reply_to_id", "inReplyToId", "parentId", "parentCommentId", "replyToId"],
    ).map(_clean_id)
    direct_raw = _coalesce(working, ["is_direct_reply_to_source", "isDirectReplyToSource", "direct_reply"])
    direct = []
    for raw_direct, in_reply, post_id in zip(direct_raw, in_reply_to_id, source_post_id):
        if not _is_missing(raw_direct):
            direct.append(_to_bool(raw_direct))
        else:
            direct.append(bool(in_reply and post_id and in_reply == post_id))

    weights = _coalesce(working, ["weight"], default=1).map(_to_weight)

    records = []
    for index in working.index:
        edge_id = _clean_id(edge_id_raw.at[index])
        if not edge_id:
            edge_id = _stable_edge_id(
                platform,
                source.at[index],
                target.at[index],
                interaction_id.at[index],
                index,
            )
        records.append(
            {
                "platform": platform,
                "source": source.at[index],
                "target": target.at[index],
                "relation": relation.at[index] or "reply",
                "edge_id": edge_id,
                "created_at": created_at.at[index],
                "weight": weights.at[index],
                "source_post_id": source_post_id.at[index],
                "interaction_id": interaction_id.at[index],
                "in_reply_to_id": in_reply_to_id.at[index],
                "is_direct_reply_to_source": bool(direct[list(working.index).index(index)]),
            }
        )

    edges = pd.DataFrame.from_records(records, columns=REPLY_EDGE_COLUMNS)
    valid_mask = edges["source"].astype(str).str.len().gt(0) & edges["target"].astype(str).str.len().gt(0)
    invalid_rows_removed = int((~valid_mask).sum())
    edges = edges.loc[valid_mask].copy()
    before_dedup = len(edges)
    edges = edges.drop_duplicates(subset=["edge_id"], keep="first").reset_index(drop=True)
    duplicate_edges_removed = before_dedup - len(edges)

    report = {
        "platform": platform,
        "input_rows": input_rows,
        "valid_edges": len(edges),
        "invalid_rows_removed": invalid_rows_removed,
        "duplicate_edges_removed": duplicate_edges_removed,
        "unique_reply_users": int(edges["source"].nunique()) if not edges.empty else 0,
        "unique_source_posts": int(edges["target"].nunique()) if not edges.empty else 0,
        "direct_replies": int(edges["is_direct_reply_to_source"].sum()) if not edges.empty else 0,
        "nested_replies": int((~edges["is_direct_reply_to_source"].astype(bool)).sum()) if not edges.empty else 0,
    }
    return edges, report


def _raw_post_attributes(raw_posts: pd.DataFrame | None, platform: str) -> dict[str, dict[str, Any]]:
    if raw_posts is None or raw_posts.empty:
        return {}
    frame = raw_posts.copy()
    if _platform_prefix(platform) == "threads":
        id_aliases = ["Thread Code", "code", "post_id", "postId", "thread_id", "id"]
    else:
        id_aliases = ["id", "post_id", "postId", "tweet_id", "tweetId"]
    post_id = _coalesce(frame, id_aliases).map(_clean_id)
    attrs = pd.DataFrame(
        {
            "original_id": post_id,
            "text": _coalesce(frame, ["text", "fullText", "full_text", "Text Content", "caption", "content"]),
            "created_at": _coalesce(frame, ["createdAt", "created_at", "Posted Date", "postedAt", "timestamp", "date"]),
            "url": _coalesce(frame, ["url", "Thread URL", "threadUrl", "twitterUrl"]),
            "like_count": _coalesce(frame, ["likeCount", "Like Count", "likes", "favoriteCount"], default=0),
            "reply_count": _coalesce(frame, ["replyCount", "Direct Reply Count", "reply_count", "replies"], default=0),
            "repost_count": _coalesce(frame, ["retweetCount", "Repost Count", "repostCount", "retweets"], default=0),
            "quote_count": _coalesce(frame, ["quoteCount", "Quote Count", "quote_count"], default=0),
            "view_count": _coalesce(frame, ["viewCount", "View Count", "view_count"], default=0),
        }
    )
    attrs = attrs[attrs["original_id"].astype(str).str.len().gt(0)].drop_duplicates("original_id")
    return attrs.set_index("original_id").to_dict(orient="index")


def build_nodes_from_reply_edges(
    edges: pd.DataFrame,
    platform: str,
    raw_posts: pd.DataFrame | None = None,
) -> pd.DataFrame:
    platform = _platform_prefix(platform)
    post_attrs = _raw_post_attributes(raw_posts, platform)
    records: list[dict[str, Any]] = []

    for node_id in sorted(edges["source"].dropna().unique(), key=str):
        username = _username_from_node(node_id, platform)
        records.append(
            {
                "node_id": node_id,
                "platform": platform,
                "node_type": "user",
                "original_id": username,
                "username": username,
                "text": "",
                "created_at": "",
                "url": "",
                "like_count": 0,
                "reply_count": 0,
                "repost_count": 0,
                "quote_count": 0,
                "view_count": 0,
            }
        )

    for node_id in sorted(edges["target"].dropna().unique(), key=str):
        original_id = _post_id_from_node(node_id, platform)
        attrs = post_attrs.get(original_id, {})
        records.append(
            {
                "node_id": node_id,
                "platform": platform,
                "node_type": "post",
                "original_id": original_id,
                "username": "",
                "text": attrs.get("text", ""),
                "created_at": attrs.get("created_at", ""),
                "url": attrs.get("url", ""),
                "like_count": attrs.get("like_count", 0),
                "reply_count": attrs.get("reply_count", 0),
                "repost_count": attrs.get("repost_count", 0),
                "quote_count": attrs.get("quote_count", 0),
                "view_count": attrs.get("view_count", 0),
            }
        )

    nodes = pd.DataFrame.from_records(records, columns=NODE_COLUMNS)
    return nodes.drop_duplicates("node_id").reset_index(drop=True)


def build_reply_graph(nodes: pd.DataFrame, edges: pd.DataFrame) -> nx.DiGraph:
    graph = nx.DiGraph()

    for row in nodes.itertuples(index=False):
        graph.add_node(
            row.node_id,
            platform=row.platform,
            node_type=row.node_type,
            original_id=row.original_id,
            username=row.username,
            text=row.text,
            created_at=row.created_at,
            url=row.url,
            like_count=row.like_count,
            reply_count=row.reply_count,
            repost_count=row.repost_count,
            quote_count=row.quote_count,
            view_count=row.view_count,
        )

    for row in edges.itertuples(index=False):
        if not graph.has_node(row.source):
            graph.add_node(row.source, platform=row.platform, node_type="user")
        if not graph.has_node(row.target):
            graph.add_node(row.target, platform=row.platform, node_type="post")

        if graph.has_edge(row.source, row.target):
            data = graph[row.source][row.target]
            data["weight"] += int(row.weight)
            data["interaction_count"] += 1
            data["edge_ids"].append(row.edge_id)
            data["interaction_ids"].append(row.interaction_id)
            data["direct_replies"] += int(bool(row.is_direct_reply_to_source))
            data["nested_replies"] += int(not bool(row.is_direct_reply_to_source))
        else:
            graph.add_edge(
                row.source,
                row.target,
                relation=row.relation,
                weight=int(row.weight),
                interaction_count=1,
                edge_ids=[row.edge_id],
                interaction_ids=[row.interaction_id],
                direct_replies=int(bool(row.is_direct_reply_to_source)),
                nested_replies=int(not bool(row.is_direct_reply_to_source)),
            )
    return graph


def prepare_reply_graph_dataset(
    reply_edges: pd.DataFrame,
    platform: str,
    raw_posts: pd.DataFrame | None = None,
) -> ReplyGraphDataset:
    edges, report = normalize_reply_edges(reply_edges, platform)
    nodes = build_nodes_from_reply_edges(edges, platform, raw_posts=raw_posts)
    graph = build_reply_graph(nodes, edges)
    report.update(
        {
            "nodes": len(nodes),
            "user_nodes": int((nodes["node_type"] == "user").sum()) if not nodes.empty else 0,
            "post_nodes": int((nodes["node_type"] == "post").sum()) if not nodes.empty else 0,
            "graph_edges_unique_user_post": graph.number_of_edges(),
        }
    )
    return ReplyGraphDataset(nodes=nodes, edges=edges, graph=graph, report=report)
