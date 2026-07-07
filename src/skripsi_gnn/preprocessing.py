"""Normalize heterogeneous Apify exports into posts and explicit interactions."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .schema import ALIASES, INTERACTION_COLUMNS, POST_COLUMNS

USERNAME_RE = re.compile(r"@([A-Za-z0-9_.]+)")


@dataclass
class NormalizedDataset:
    posts: pd.DataFrame
    interactions: pd.DataFrame
    report: dict[str, Any]


def _column_token(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip() or value.strip().lower() in {"nan", "none", "null"}
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _candidate_columns(frame: pd.DataFrame, aliases: list[str]) -> list[str]:
    columns_by_token = {_column_token(column): column for column in frame.columns}
    return [
        columns_by_token[token]
        for token in (_column_token(alias) for alias in aliases)
        if token in columns_by_token
    ]


def _coalesce(frame: pd.DataFrame, aliases: list[str]) -> pd.Series:
    result = pd.Series([None] * len(frame), index=frame.index, dtype="object")
    for column in _candidate_columns(frame, aliases):
        source = frame[column]
        mask = result.map(_is_missing) & ~source.map(_is_missing)
        result.loc[mask] = source.loc[mask]
    return result


def _parse_structure(value: Any) -> Any:
    if isinstance(value, (list, tuple, set, dict)):
        return value
    if _is_missing(value) or not isinstance(value, str):
        return value
    text = value.strip()
    if not text or text[0] not in "[{(":
        return value
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(text)
        except (ValueError, SyntaxError, json.JSONDecodeError):
            continue
    return value


def _username_from_value(value: Any) -> str | None:
    value = _parse_structure(value)
    if isinstance(value, dict):
        preferred_keys = (
            "username",
            "userName",
            "screen_name",
            "handle",
            "authorUsername",
            "name",
        )
        for key in preferred_keys:
            if key in value:
                username = _username_from_value(value[key])
                if username:
                    return username
        for nested in value.values():
            if isinstance(nested, dict):
                username = _username_from_value(nested)
                if username:
                    return username
        return None
    if isinstance(value, (list, tuple, set)):
        for item in value:
            username = _username_from_value(item)
            if username:
                return username
        return None
    if _is_missing(value):
        return None

    text = str(value).strip()
    url_match = re.search(r"(?:x\.com|twitter\.com|threads\.net)/@?([^/?#]+)", text)
    if url_match:
        text = url_match.group(1)
    text = text.lstrip("@").strip().lower()
    return text if re.fullmatch(r"[a-z0-9_.]+", text) else None


def _mentions_from_value(value: Any, text: str) -> list[str]:
    parsed = _parse_structure(value)
    candidates: list[Any] = []
    if isinstance(parsed, dict):
        candidates.extend(parsed.values())
    elif isinstance(parsed, (list, tuple, set)):
        candidates.extend(parsed)
    elif not _is_missing(parsed):
        candidates.extend(re.split(r"[,;\s]+", str(parsed)))

    usernames = {
        username
        for candidate in candidates
        if (username := _username_from_value(candidate))
    }
    usernames.update(match.lower() for match in USERNAME_RE.findall(text or ""))
    return sorted(usernames)


def _to_number(value: Any) -> float:
    if _is_missing(value):
        return 0.0
    text = str(value).replace(",", "").strip()
    try:
        return max(float(text), 0.0)
    except ValueError:
        return 0.0


def _stable_post_id(platform: str, author: str, created_at: Any, text: str) -> str:
    raw = f"{platform}|{author}|{created_at}|{text}".encode("utf-8")
    return f"generated-{hashlib.sha1(raw).hexdigest()[:16]}"


def _clean_text(value: Any) -> str:
    if _is_missing(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def normalize_dataset(
    frame: pd.DataFrame,
    platform: str,
    keyword: str = "radikalisme",
    require_keyword: bool = True,
) -> NormalizedDataset:
    """Return canonical posts and actor-to-actor interactions.

    Aggregate reply/repost counts are retained as post attributes, but never
    converted into edges. An edge requires an explicit target username.
    """

    if platform.lower() not in {"x", "threads"}:
        raise ValueError("platform must be 'x' or 'threads'")
    if frame.empty:
        raise ValueError("Dataset is empty.")

    raw_count = len(frame)
    working = frame.copy()
    text = _coalesce(working, ALIASES["text"]).map(_clean_text)
    if require_keyword and keyword.strip():
        mask = text.str.contains(keyword.strip(), case=False, na=False, regex=False)
        working = working.loc[mask].copy()
        text = text.loc[mask]
    keyword_count = len(working)

    authors_raw = _coalesce(working, ALIASES["author"])
    authors = authors_raw.map(_username_from_value)
    valid_author_mask = authors.notna()
    invalid_author_rows = int((~valid_author_mask).sum())
    working = working.loc[valid_author_mask].copy()
    text = text.loc[valid_author_mask]
    authors = authors.loc[valid_author_mask]

    post_ids_raw = _coalesce(working, ALIASES["post_id"])
    created_raw = _coalesce(working, ALIASES["created_at"])
    created_at = pd.to_datetime(created_raw, errors="coerce", utc=True)
    likes = _coalesce(working, ALIASES["like_count"]).map(_to_number)
    replies = _coalesce(working, ALIASES["reply_count"]).map(_to_number)
    reposts = _coalesce(working, ALIASES["repost_count"]).map(_to_number)
    mentions_raw = _coalesce(working, ALIASES["mentions"])
    reply_targets = _coalesce(working, ALIASES["reply_target"]).map(_username_from_value)
    repost_targets = _coalesce(working, ALIASES["repost_target"]).map(_username_from_value)

    records: list[dict[str, Any]] = []
    interaction_records: list[dict[str, Any]] = []

    for index in working.index:
        author = authors.at[index]
        post_text = text.at[index]
        raw_post_id = post_ids_raw.at[index]
        post_id = (
            str(raw_post_id).strip()
            if not _is_missing(raw_post_id)
            else _stable_post_id(platform, author, created_raw.at[index], post_text)
        )
        mentioned_users = _mentions_from_value(mentions_raw.at[index], post_text)

        records.append(
            {
                "platform": platform.lower(),
                "post_id": post_id,
                "author": author,
                "text": post_text,
                "created_at": created_at.at[index],
                "like_count": likes.at[index],
                "reply_count": replies.at[index],
                "repost_count": reposts.at[index],
                "mentions": "|".join(mentioned_users),
            }
        )

        targets = [
            ("reply", reply_targets.at[index]),
            ("repost", repost_targets.at[index]),
        ]
        targets.extend(("mention", username) for username in mentioned_users)
        for interaction_type, target in targets:
            if not target or target == author:
                continue
            interaction_records.append(
                {
                    "platform": platform.lower(),
                    "post_id": post_id,
                    "source": author,
                    "target": target,
                    "interaction_type": interaction_type,
                    "created_at": created_at.at[index],
                }
            )

    posts = pd.DataFrame.from_records(records, columns=POST_COLUMNS)
    before_deduplication = len(posts)
    posts = posts.drop_duplicates(subset=["platform", "post_id"], keep="first")
    valid_post_ids = set(posts["post_id"])

    interactions = pd.DataFrame.from_records(
        interaction_records, columns=INTERACTION_COLUMNS
    )
    if not interactions.empty:
        interactions = interactions[interactions["post_id"].isin(valid_post_ids)]
        interactions = interactions.drop_duplicates(
            subset=["platform", "post_id", "source", "target", "interaction_type"]
        ).reset_index(drop=True)

    report = {
        "input_rows": raw_count,
        "keyword_rows": keyword_count,
        "valid_posts": len(posts),
        "invalid_author_rows": invalid_author_rows,
        "duplicate_posts_removed": before_deduplication - len(posts),
        "explicit_interactions": len(interactions),
        "detected_columns": {
            field: _candidate_columns(frame, aliases)
            for field, aliases in ALIASES.items()
        },
    }
    return NormalizedDataset(
        posts=posts.reset_index(drop=True),
        interactions=interactions,
        report=report,
    )
