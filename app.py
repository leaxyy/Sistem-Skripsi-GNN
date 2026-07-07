from __future__ import annotations

import hashlib
import html
import secrets
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from skripsi_gnn.analysis import (  # noqa: E402
    analyze_graph,
    compare_research_objective,
    compare_summaries,
)
from skripsi_gnn.exporting import build_result_zip  # noqa: E402
from skripsi_gnn.gnn_service import gnn_available, train_graph_autoencoder_isolated  # noqa: E402
from skripsi_gnn.reply_graph import prepare_reply_graph_dataset  # noqa: E402
from skripsi_gnn.visualization import embedding_figure, graph_figure  # noqa: E402


SAMPLE_X_EDGES = ROOT / "data" / "interactions" / "x_reply_edges_capped3_1327.csv"
SAMPLE_THREADS_EDGES = ROOT / "data" / "interactions" / "threads_reply_edges_capped3_1273.csv"
SAMPLE_X_POSTS = ROOT / "data" / "posts" / "5000_tweets.csv"
SAMPLE_THREADS_POSTS = ROOT / "data" / "posts" / "5000_threads.csv"
EXPORT_FILE_NAME = "hasil_reply_graph_x_threads.zip"
STATIC_EXPORT_DIRECTORY = ROOT / "static"
EXPORT_TTL_SECONDS = 24 * 60 * 60


# -----------------------------------------------------------------------------
# Data helpers
# -----------------------------------------------------------------------------

def read_csv(source) -> pd.DataFrame:
    try:
        return pd.read_csv(source, sep=None, engine="python")
    except (UnicodeDecodeError, pd.errors.ParserError):
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_csv(source, encoding="latin-1")


def cleanup_stale_exports(active_file_name: str | None = None) -> None:
    """Remove old generated archives without touching a session's active export."""
    if not STATIC_EXPORT_DIRECTORY.exists():
        return
    cutoff = time.time() - EXPORT_TTL_SECONDS
    for path in STATIC_EXPORT_DIRECTORY.glob("hasil_reply_graph_x_threads_*.zip*"):
        if path.name == active_file_name:
            continue
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            # Windows dapat menahan file yang sedang diunduh oleh browser.
            # Arsip terkunci dilewati dan dicoba lagi pada pembersihan berikutnya.
            continue


def build_persistent_export(
    results: dict,
    session_token: str,
) -> tuple[bytes, str, str]:
    """Build a session-isolated ZIP and return its bytes, version, and filename."""
    archive = build_result_zip(results)
    version = hashlib.sha256(archive).hexdigest()[:12]
    export_file_name = (
        f"hasil_reply_graph_x_threads_{session_token}_{version}.zip"
    )
    export_path = STATIC_EXPORT_DIRECTORY / export_file_name
    STATIC_EXPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    cleanup_stale_exports(active_file_name=export_file_name)
    if not export_path.exists():
        temporary_path = STATIC_EXPORT_DIRECTORY / (
            f".{export_file_name}.{secrets.token_hex(6)}.tmp"
        )
        try:
            temporary_path.write_bytes(archive)
            temporary_path.replace(export_path)
        finally:
            temporary_path.unlink(missing_ok=True)
    return archive, version, export_file_name


def analyze_reply_platform(
    reply_edges_frame: pd.DataFrame,
    platform: str,
    raw_posts_frame: pd.DataFrame | None = None,
):
    dataset = prepare_reply_graph_dataset(
        reply_edges_frame,
        platform=platform,
        raw_posts=raw_posts_frame,
    )
    summary, top_nodes = analyze_graph(dataset.graph)
    return {
        "raw_edges": reply_edges_frame,
        "nodes": dataset.nodes,
        "edges": dataset.edges,
        "graph": dataset.graph,
        "summary": summary,
        "actors": top_nodes,
        "report": dataset.report,
        "gnn": None,
    }


def load_sample_inputs():
    sample_files = {
        "interaksi X": SAMPLE_X_EDGES,
        "interaksi Threads": SAMPLE_THREADS_EDGES,
        "postingan X": SAMPLE_X_POSTS,
        "postingan Threads": SAMPLE_THREADS_POSTS,
    }
    missing = [label for label, path in sample_files.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"File data contoh tidak ditemukan: {', '.join(missing)}.")
    return {
        "x_edges": read_csv(SAMPLE_X_EDGES),
        "threads_edges": read_csv(SAMPLE_THREADS_EDGES),
        "x_raw": read_csv(SAMPLE_X_POSTS),
        "threads_raw": read_csv(SAMPLE_THREADS_POSTS),
    }


def load_uploaded_inputs(x_edges_upload, threads_edges_upload, x_raw_upload, threads_raw_upload):
    required_uploads = {
        "data postingan X": x_raw_upload,
        "data postingan Threads": threads_raw_upload,
        "data interaksi X": x_edges_upload,
        "data interaksi Threads": threads_edges_upload,
    }
    missing = [label for label, upload in required_uploads.items() if upload is None]
    if missing:
        raise ValueError(f"Unggah seluruh data wajib: {', '.join(missing)}.")
    return {
        "x_edges": read_csv(x_edges_upload),
        "threads_edges": read_csv(threads_edges_upload),
        "x_raw": read_csv(x_raw_upload),
        "threads_raw": read_csv(threads_raw_upload),
    }


# -----------------------------------------------------------------------------
# UI helpers
# -----------------------------------------------------------------------------

def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

        :root {
            --ink: #0E1013;
            --ink-soft: #171A1F;
            --ink-line: #2B2F37;
            --paper: #FBFAF6;
            --paper-line: #DEDACD;
            --ink-text: #E9E7DF;
            --ink-muted: #9498A0;
            --paper-text: #17181A;
            --paper-muted: #6B6A62;
            --x-accent: #F5F3EC;
            --threads-accent: #C1702E;
        }

        html, body, [class*="css"] {
            font-family: 'IBM Plex Sans', -apple-system, sans-serif;
        }
        .mono { font-family: 'IBM Plex Mono', ui-monospace, monospace; }

        .stApp {
            background: var(--ink);
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1280px;
        }
        h1, h2, h3, h4, .section-title h2, .section-title h3 {
            font-family: 'Space Grotesk', sans-serif !important;
            color: var(--ink-text) !important;
            letter-spacing: -.01em;
        }
        p, li, span, label, div { color: var(--ink-text); }
        [data-testid="stCaptionContainer"], .stCaption { color: var(--ink-muted) !important; }

        div[data-testid="stSidebar"] {
            background: var(--ink-soft);
            border-right: 1px solid var(--ink-line);
        }
        div[data-testid="stSidebar"] * { color: var(--ink-text) !important; }
        div[data-testid="stSidebar"] .stCaption, div[data-testid="stSidebar"] small {
            color: var(--ink-muted) !important;
        }
        div[data-testid="stSidebar"] h3, div[data-testid="stSidebar"] h4 {
            font-family: 'IBM Plex Mono', monospace !important;
            text-transform: uppercase;
            font-size: .82rem !important;
            letter-spacing: .08em;
            color: var(--ink-muted) !important;
            border-top: 1px solid var(--ink-line);
            padding-top: 14px;
            margin-top: 6px !important;
        }
        div[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
            background: transparent;
            border: 1px dashed var(--ink-line);
            border-radius: 4px;
        }
        div[data-testid="stSidebar"] .stButton button {
            border-radius: 3px !important;
            font-family: 'IBM Plex Mono', monospace !important;
            letter-spacing: .03em;
        }

        /* ---- Hero / instrument header ---- */
        .hero {
            position: relative;
            overflow: hidden;
            padding: 34px 38px 30px;
            border: 1px solid var(--ink-line);
            border-radius: 6px;
            background: var(--ink-soft);
            margin-bottom: 22px;
        }
        .hero-eyebrow {
            font-family: 'IBM Plex Mono', monospace;
            font-size: .76rem;
            letter-spacing: .14em;
            text-transform: uppercase;
            color: var(--threads-accent);
            display: flex;
            align-items: center;
            gap: .6rem;
            margin-bottom: 14px;
        }
        .hero-eyebrow::before {
            content: "";
            width: 7px; height: 7px;
            background: var(--threads-accent);
            border-radius: 1px;
            display: inline-block;
        }
        .hero-grid {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            gap: 24px;
        }
        .hero h1 {
            font-size: 2.15rem;
            line-height: 1.15;
            margin: 0 0 .65rem 0;
            letter-spacing: -.02em;
            max-width: 640px;
        }
        .hero p {
            max-width: 620px;
            font-size: .98rem;
            line-height: 1.65;
            color: var(--ink-muted) !important;
            margin: 0;
        }
        .hero-motif { flex-shrink: 0; opacity: .92; }
        .hero-readout {
            margin-top: 18px;
            padding-top: 16px;
            border-top: 1px solid var(--ink-line);
            display: flex;
            gap: 28px;
            flex-wrap: wrap;
            font-family: 'IBM Plex Mono', monospace;
            font-size: .8rem;
            color: var(--ink-muted);
        }
        .hero-readout b { color: var(--ink-text); font-weight: 600; }

        .section-title {
            display: flex;
            align-items: baseline;
            gap: .6rem;
            margin: .3rem 0 .8rem;
        }

        /* ---- Sequence cards (numbered = real pipeline order) ---- */
        .step-card {
            background: var(--ink-soft);
            border: 1px solid var(--ink-line);
            border-radius: 6px;
            padding: 18px 18px 16px;
            min-height: 128px;
            position: relative;
        }
        .step-card .index {
            font-family: 'IBM Plex Mono', monospace;
            font-size: .74rem;
            color: var(--threads-accent);
            letter-spacing: .06em;
            margin-bottom: 10px;
        }
        .step-card h3 {
            font-size: .98rem;
            margin: 0 0 6px 0;
            color: var(--ink-text) !important;
        }
        .step-card p {
            color: var(--ink-muted) !important;
            margin: 0;
            font-size: .87rem;
            line-height: 1.55;
        }

        /* ---- Paper surfaces: cards that hold data/readouts ---- */
        .soft-card, .metric-card, .callout {
            background: var(--paper);
            border: 1px solid var(--paper-line);
            border-radius: 4px;
            color: var(--paper-text);
        }
        .soft-card { padding: 16px 18px; margin-bottom: 14px; }
        .soft-card, .soft-card * { color: var(--paper-text) !important; }
        .metric-card {
            padding: 14px 16px 13px;
            min-height: 106px;
            border-top: 3px solid var(--paper-text);
            border-radius: 2px;
        }
        .metric-card.threads { border-top-color: var(--threads-accent); }
        .metric-card .label {
            color: var(--paper-muted) !important;
            font-family: 'IBM Plex Mono', monospace;
            font-size: .72rem;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: .06em;
            margin-bottom: 8px;
        }
        .metric-card .value {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.66rem;
            line-height: 1.05;
            font-weight: 700;
            letter-spacing: -.02em;
            color: var(--paper-text) !important;
        }
        .metric-card .note {
            color: var(--paper-muted) !important;
            font-family: 'IBM Plex Mono', monospace;
            font-size: .74rem;
            margin-top: 5px;
        }
        .platform-pill {
            display: flex;
            align-items: baseline;
            gap: .55rem;
            padding: 0 0 10px;
            border-bottom: 2px solid var(--x-accent);
            color: var(--ink-text) !important;
            font-family: 'Space Grotesk', sans-serif;
            font-weight: 600;
            font-size: 1.05rem;
            margin-bottom: 1rem;
        }
        .platform-pill .tag {
            font-family: 'IBM Plex Mono', monospace;
            font-size: .72rem;
            color: var(--ink-muted) !important;
            font-weight: 400;
            letter-spacing: .04em;
        }
        .platform-pill.threads { border-bottom-color: var(--threads-accent); }
        .callout {
            padding: 16px 18px;
            border-left: 3px solid var(--threads-accent);
            border-radius: 2px;
            margin: 12px 0 18px 0;
        }
        .callout strong { color: var(--paper-text) !important; }
        .mini-muted {
            color: var(--paper-muted) !important;
            font-size: .9rem;
            line-height: 1.65;
        }
        .callout, .callout * { color: var(--paper-text); }
        .status-dot {
            display: inline-block;
            width: 7px;
            height: 7px;
            border-radius: 1px;
            background: var(--threads-accent);
            margin-right: 8px;
        }
        .status-dot.wait { background: var(--ink-muted); }
        .footer-note {
            text-align: center;
            color: var(--ink-muted) !important;
            font-family: 'IBM Plex Mono', monospace;
            font-size: .78rem;
            letter-spacing: .04em;
            padding: 20px 0 4px;
            border-top: 1px solid var(--ink-line);
            margin-top: 18px;
        }
        [data-testid="stMetricValue"] {
            font-family: 'Space Grotesk', sans-serif !important;
            font-weight: 700 !important;
            color: var(--ink-text) !important;
        }
        [data-testid="stMetricLabel"] { color: var(--ink-muted) !important; }
        .stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--ink-line); }
        .stTabs [data-baseweb="tab"] {
            font-family: 'IBM Plex Mono', monospace;
            font-size: .85rem;
            color: var(--ink-muted);
            background: transparent;
        }
        .stTabs [aria-selected="true"] {
            color: var(--ink-text) !important;
            border-bottom: 2px solid var(--threads-accent) !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] > div > div[data-testid="stVerticalBlock"] {
            background: transparent;
        }
        div[data-testid="stExpander"], .stContainer, [data-testid="stForm"] {
            border-color: var(--ink-line) !important;
        }
        [data-testid="stDataFrame"] { border: 1px solid var(--ink-line); border-radius: 4px; }

        /* Refined academic dashboard theme */
        /* Disabled after visual review.
        :root {
            --ui-navy: #081A35;
            --ui-navy-soft: #0F2A4F;
            --ui-blue: #2563EB;
            --ui-cyan: #22D3EE;
            --ui-violet: #7C3AED;
            --ui-canvas: #EEF3F9;
            --ui-surface: #FFFFFF;
            --ui-border: #DCE5F0;
            --ui-text: #172033;
            --ui-muted: #64748B;
        }
        html, body, [class*="css"], .stApp {
            font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }
        .stApp {
            background: radial-gradient(circle at 94% 0%, rgba(37, 99, 235, .11), transparent 30rem), var(--ui-canvas);
        }
        [data-testid="stHeader"] { background: transparent; }
        .block-container { padding-top: 1.8rem; padding-bottom: 3.5rem; max-width: 1320px; }
        [data-testid="stAppViewContainer"] h1,
        [data-testid="stAppViewContainer"] h2,
        [data-testid="stAppViewContainer"] h3,
        [data-testid="stAppViewContainer"] h4 { color: var(--ui-text) !important; }
        [data-testid="stAppViewContainer"] p,
        [data-testid="stAppViewContainer"] li,
        [data-testid="stAppViewContainer"] label { color: var(--ui-text); }
        [data-testid="stCaptionContainer"], .stCaption { color: var(--ui-muted) !important; }

        div[data-testid="stSidebar"] {
            background: linear-gradient(180deg, var(--ui-navy), var(--ui-navy-soft));
            border-right: 1px solid rgba(255,255,255,.08);
        }
        div[data-testid="stSidebar"] * { color: #EAF1FB !important; }
        div[data-testid="stSidebar"] .stCaption,
        div[data-testid="stSidebar"] small { color: #A9B8CD !important; }
        div[data-testid="stSidebar"] h3,
        div[data-testid="stSidebar"] h4 { color: #A9B8CD !important; border-top-color: rgba(255,255,255,.10); }
        div[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
            background: rgba(255,255,255,.055);
            border-color: rgba(255,255,255,.25);
            border-radius: 10px;
        }
        div[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
            color: var(--ui-navy) !important;
            background: #FFFFFF !important;
            border: 0 !important;
        }
        div[data-testid="stSidebar"] .stButton button {
            min-height: 2.8rem;
            border: 0 !important;
            border-radius: 9px !important;
            background: linear-gradient(135deg, #3B82F6, var(--ui-cyan)) !important;
            font-weight: 700 !important;
        }

        .hero {
            padding: 38px 42px 30px;
            border: 0;
            border-radius: 20px;
            background: linear-gradient(125deg, var(--ui-navy) 0%, #123B78 58%, var(--ui-blue) 100%);
            box-shadow: 0 18px 45px rgba(15, 55, 115, .24);
            margin-bottom: 24px;
        }
        .hero::after {
            content: "";
            position: absolute;
            width: 310px;
            height: 310px;
            border-radius: 50%;
            right: -110px;
            top: -150px;
            background: rgba(34, 211, 238, .16);
        }
        .hero-eyebrow { position: relative; z-index: 1; color: #8EEBFF; font-weight: 700; }
        .hero-eyebrow::before {
            background: var(--ui-cyan);
            border-radius: 50%;
            box-shadow: 0 0 0 4px rgba(34,211,238,.14);
        }
        .hero-grid { position: relative; z-index: 1; }
        .hero h1 {
            max-width: 760px;
            font-size: clamp(2rem, 3.5vw, 3rem);
            line-height: 1.08;
            color: #FFFFFF !important;
        }
        .hero p { max-width: 720px; color: #CAD8EE !important; line-height: 1.7; }
        .hero-motif { opacity: .68; }
        .hero-readout {
            position: relative;
            z-index: 1;
            margin-top: 24px;
            padding-top: 18px;
            border-top-color: rgba(255,255,255,.16);
            color: #AFC2DF;
        }
        .hero-readout span { color: #AFC2DF; }
        .hero-readout b { color: #FFFFFF; }

        .step-card {
            min-height: 132px;
            padding: 20px 21px 18px;
            border: 1px solid var(--ui-border);
            border-radius: 14px;
            background: var(--ui-surface);
            box-shadow: 0 6px 20px rgba(15,35,65,.045);
            transition: transform .2s ease, box-shadow .2s ease;
        }
        .step-card:hover { transform: translateY(-2px); box-shadow: 0 12px 30px rgba(15,35,65,.09); }
        .step-card .index {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 30px;
            height: 30px;
            border-radius: 9px;
            background: #E8F0FF;
            color: #1D4ED8;
            font-weight: 700;
        }
        .step-card h3 { color: var(--ui-text) !important; }
        .step-card p { color: var(--ui-muted) !important; }

        .soft-card, .metric-card, .callout {
            color: var(--ui-text);
            background: var(--ui-surface);
            border-color: var(--ui-border);
        }
        .soft-card { border-radius: 12px; }
        .soft-card, .soft-card * { color: var(--ui-text) !important; }
        .metric-card {
            min-height: 110px;
            padding: 16px 17px 14px;
            border-top: 4px solid var(--ui-blue);
            border-radius: 12px;
            box-shadow: 0 6px 18px rgba(15,35,65,.05);
        }
        .metric-card.threads { border-top-color: var(--ui-violet); }
        .metric-card .label, .metric-card .note { color: var(--ui-muted) !important; }
        .metric-card .value { color: var(--ui-text) !important; }
        .platform-pill {
            padding: 12px 15px;
            border: 0;
            border-left: 4px solid var(--ui-blue);
            border-radius: 10px;
            background: var(--ui-surface);
            color: var(--ui-text) !important;
        }
        .platform-pill.threads { border-left-color: var(--ui-violet); }
        .platform-pill .tag { color: var(--ui-muted) !important; }
        .callout {
            padding: 17px 19px;
            border-left: 4px solid var(--ui-blue);
            border-radius: 12px;
            box-shadow: 0 5px 16px rgba(15,35,65,.04);
        }
        .callout, .callout *, .callout strong { color: var(--ui-text) !important; }
        .mini-muted { color: var(--ui-muted) !important; }
        .status-dot { border-radius: 50%; background: #34D399; box-shadow: 0 0 0 4px rgba(52,211,153,.12); }
        .status-dot.wait { background: #FBBF24; box-shadow: 0 0 0 4px rgba(251,191,36,.12); }

        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            padding: 5px;
            border: 1px solid var(--ui-border);
            border-radius: 12px;
            background: #E5ECF6;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 9px 16px;
            border-radius: 8px;
            color: var(--ui-muted);
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            color: #1D4ED8 !important;
            border: 0 !important;
            background: #FFFFFF !important;
            box-shadow: 0 2px 8px rgba(15,35,65,.08);
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-color: var(--ui-border) !important;
            border-radius: 14px !important;
            background: var(--ui-surface);
            box-shadow: 0 6px 20px rgba(15,35,65,.045);
        }
        div[data-testid="stExpander"], [data-testid="stForm"] {
            border-color: var(--ui-border) !important;
            background: var(--ui-surface);
        }
        [data-testid="stDataFrame"] {
            overflow: hidden;
            border: 1px solid var(--ui-border);
            border-radius: 10px;
        }
        [data-testid="stMetricValue"] { color: var(--ui-text) !important; }
        [data-testid="stMetricLabel"] { color: var(--ui-muted) !important; }
        [data-testid="stDownloadButton"] button,
        [data-testid="stBaseButton-primary"] {
            border: 0 !important;
            border-radius: 9px !important;
            background: linear-gradient(135deg, #1D4ED8, #3B82F6) !important;
            box-shadow: 0 8px 18px rgba(37,99,235,.20);
            font-weight: 700 !important;
        }
        [data-testid="stAlert"] { border-radius: 12px; }
        .footer-note { color: var(--ui-muted) !important; border-top-color: var(--ui-border); }

        @media (max-width: 800px) {
            .block-container { padding: 1rem .8rem 2.5rem; }
            .hero { padding: 28px 24px 24px; border-radius: 16px; }
            .hero-grid { align-items: flex-start; }
            .hero-motif { display: none; }
            .hero h1 { font-size: 2rem; }
            .hero-readout { gap: 12px; flex-direction: column; }
            .step-card { min-height: auto; }
        }
        */

        /* Keep the hero copy from collapsing into a narrow flex item. */
        .hero-grid {
            display: grid !important;
            grid-template-columns: minmax(0, 1fr) 200px !important;
            align-items: end !important;
            gap: 32px !important;
            width: 100% !important;
        }
        .hero-grid > div:first-child {
            width: 100% !important;
            min-width: 0 !important;
        }
        .hero h1 {
            width: 100% !important;
            max-width: 760px !important;
            overflow-wrap: normal !important;
            word-break: normal !important;
            white-space: normal !important;
        }
        .hero p {
            width: 100% !important;
            max-width: 720px !important;
            overflow-wrap: normal !important;
            word-break: normal !important;
        }
        .hero-motif {
            width: 200px !important;
            height: 120px !important;
            justify-self: end;
        }
        @media (max-width: 760px) {
            .hero-grid { grid-template-columns: minmax(0, 1fr) !important; }
            .hero-motif { display: none !important; }
            .hero h1 { font-size: 1.8rem !important; }
        }

        /* Distribute the primary navigation tabs evenly across the page. */
        .stTabs [data-baseweb="tab-list"] {
            display: flex !important;
            width: 100% !important;
            gap: 0 !important;
        }
        .stTabs [data-baseweb="tab"] {
            flex: 1 1 0 !important;
            justify-content: center !important;
            min-width: 0 !important;
            padding: .75rem 1rem !important;
            text-align: center !important;
        }
        .stTabs [data-baseweb="tab"] > div {
            width: 100% !important;
            justify-content: center !important;
        }
        .export-download {
            display: flex;
            width: 100%;
            min-height: 2.75rem;
            align-items: center;
            justify-content: center;
            border: 1px solid #C1702E;
            border-radius: 4px;
            background: #C1702E;
            color: #FFFFFF !important;
            font-weight: 600;
            text-decoration: none !important;
            transition: background .15s ease, border-color .15s ease;
        }
        .export-download:hover {
            background: #D37A35;
            border-color: #D37A35;
            color: #FFFFFF !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def fmt_number(value) -> str:
    if isinstance(value, float):
        if abs(value) < 1 and value != 0:
            return f"{value:.6f}"
        return f"{value:,.2f}".replace(",", ".")
    try:
        return f"{int(value):,}".replace(",", ".")
    except (TypeError, ValueError):
        return str(value)


def html_card(label: str, value, note: str = "") -> str:
    return f"""
        <div class="metric-card">
            <div class="label">{html.escape(label)}</div>
            <div class="value">{html.escape(fmt_number(value))}</div>
            <div class="note">{html.escape(note)}</div>
        </div>
    """


HERO_MOTIF_SVG = """
<svg class="hero-motif" width="200" height="120" viewBox="0 0 200 120" xmlns="http://www.w3.org/2000/svg">
  <g stroke="#3A3F49" stroke-width="1">
    <line x1="30" y1="26" x2="86" y2="52"/>
    <line x1="86" y1="52" x2="150" y2="22"/>
    <line x1="86" y1="52" x2="70" y2="96"/>
    <line x1="86" y1="52" x2="132" y2="86"/>
    <line x1="132" y1="86" x2="176" y2="70"/>
    <line x1="30" y1="26" x2="18" y2="70"/>
    <line x1="70" y1="96" x2="118" y2="108"/>
  </g>
  <circle cx="30" cy="26" r="4" fill="#F5F3EC"/>
  <circle cx="18" cy="70" r="3" fill="#6B6F78"/>
  <circle cx="86" cy="52" r="6" fill="#F5F3EC"/>
  <circle cx="150" cy="22" r="3.5" fill="#6B6F78"/>
  <circle cx="70" cy="96" r="3.5" fill="#6B6F78"/>
  <circle cx="132" cy="86" r="5" fill="#C1702E"/>
  <circle cx="176" cy="70" r="3" fill="#C1702E"/>
  <circle cx="118" cy="108" r="3" fill="#C1702E"/>
</svg>
"""


def render_hero() -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-eyebrow">Sistem Penelitian &middot; SNA + GNN</div>
            <div class="hero-grid">
                <div>
                    <h1>Analisis Respons X dan Threads<br>Berbasis Kata Kunci Tunggal<br>Menggunakan Graph Neural Network</h1>
                    <p>
                        Dashboard penelitian untuk membentuk graf reply, menghitung metrik
                        jaringan, dan menghasilkan node embedding sebagai representasi struktur
                        respons pengguna pada kedua platform.
                    </p>
                </div>
                {HERO_MOTIF_SVG.strip()}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_workflow_cards() -> None:
    columns = st.columns(3)
    items = [
        ("01", "Input data", "Unggah edge reply X dan Threads dalam format user pembalas \u2192 post asal."),
        ("02", "Analisis SNA", "Hitung node, edge, density, centrality, direct reply, dan nested reply."),
        ("03", "GNN", "Latih Graph Autoencoder untuk menghasilkan embedding struktur graf."),
    ]
    for column, (index, title, text) in zip(columns, items):
        with column:
            st.markdown(
                f"""
                <div class="step-card">
                    <div class="index">{index}</div>
                    <h3>{html.escape(title)}</h3>
                    <p>{html.escape(text)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_sidebar_guide(use_samples: bool) -> None:
    mode_text = "Data contoh aktif" if use_samples else "Mode upload manual"
    mode_dot = "status-dot" if use_samples else "status-dot wait"
    st.markdown(
        f"""
        <div style="border: 1px solid var(--ink-line); border-radius: 4px; padding: 12px 14px; background: rgba(255,255,255,.02);">
            <div class="mono" style="font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; color:var(--ink-muted); margin-bottom:8px;">Status mode</div>
            <div><span class="{mode_dot}"></span>{html.escape(mode_text)}</div>
            <div style="font-size:.82rem; color:#9498A0 !important; margin-top:8px; line-height:1.55;">
                Data X dan Threads final tersedia dalam mode perbandingan capped 3.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_summary_cards(summary: dict, platform: str = "x"):
    cards = [
        ("Node", summary.get("nodes", 0), "user + post"),
        ("User node", summary.get("user_nodes", 0), "akun pembalas"),
        ("Post node", summary.get("post_nodes", 0), "unggahan asal"),
        ("Edge unik", summary.get("edges", 0), "relasi user-post"),
        ("Interaksi", summary.get("interactions", 0), "total reply"),
        ("Direct reply", summary.get("direct_replies", 0), "balasan langsung"),
        ("Nested reply", summary.get("nested_replies", 0), "balasan bertingkat"),
        ("Density", summary.get("density", 0), "kepadatan graf"),
    ]
    card_class = "metric-card threads" if platform == "threads" else "metric-card"
    columns = st.columns(4)
    for index, (label, value, note) in enumerate(cards):
        with columns[index % 4]:
            st.markdown(
                f"""
                <div class="{card_class}">
                    <div class="label">{html.escape(label)}</div>
                    <div class="value">{html.escape(fmt_number(value))}</div>
                    <div class="note">{html.escape(note)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_temporary_conclusion(results: dict) -> None:
    x_summary = results.get("x", {}).get("summary", {})
    if not x_summary:
        return

    if "threads" in results:
        threads_summary = results["threads"]["summary"]
        text = (
            "Data X dan Threads sudah terbaca. Sistem siap membandingkan struktur jaringan "
            "berdasarkan jumlah node, edge, density, centrality, serta hasil embedding GNN."
        )
        detail = (
            f"X memiliki <strong>{fmt_number(x_summary.get('interactions', 0))}</strong> interaksi reply, "
            f"<strong>{fmt_number(x_summary.get('user_nodes', 0))}</strong> user node, dan "
            f"<strong>{fmt_number(x_summary.get('post_nodes', 0))}</strong> post node. "
            f"Threads memiliki <strong>{fmt_number(threads_summary.get('interactions', 0))}</strong> interaksi reply, "
            f"<strong>{fmt_number(threads_summary.get('user_nodes', 0))}</strong> user node, dan "
            f"<strong>{fmt_number(threads_summary.get('post_nodes', 0))}</strong> post node."
        )
        status = "Perbandingan aktif"
    else:
        text = (
            "Jaringan reply X sudah dapat dianalisis. Kesimpulan perbandingan final masih "
            "menunggu data reply Threads agar relasi yang dibandingkan tetap seimbang."
        )
        detail = (
            f"X memiliki <strong>{fmt_number(x_summary.get('interactions', 0))}</strong> interaksi reply, "
            f"<strong>{fmt_number(x_summary.get('user_nodes', 0))}</strong> user node, dan "
            f"<strong>{fmt_number(x_summary.get('post_nodes', 0))}</strong> post node."
        )
        status = "Kesimpulan sementara"

    st.markdown(
        f"""
        <div class="callout">
            <div class="mono" style="font-weight:600; font-size:.98rem; margin-bottom:6px; letter-spacing:.01em;">{html.escape(status).upper()}</div>
            <div class="mini-muted">
                {html.escape(text)} {detail}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_platform_analysis(platform: str, result: dict):
    label = "X (Twitter)" if platform == "x" else "Threads"
    pill_class = "platform-pill" if platform == "x" else "platform-pill threads"
    tag = "PLATFORM_A" if platform == "x" else "PLATFORM_B"

    st.markdown(
        f"<div class='{pill_class}'>{html.escape(label)}<span class='tag'>{tag}</span></div>",
        unsafe_allow_html=True,
    )
    show_summary_cards(result["summary"], platform=platform)

    st.markdown("<br>", unsafe_allow_html=True)
    graph_col, table_col = st.columns([1.15, 1])
    with graph_col:
        with st.container(border=True):
            st.markdown("**Visualisasi jaringan reply**")
            graph_view = st.radio(
                "Tampilan graf",
                ["Komponen terbesar", "150 node teratas"],
                horizontal=True,
                key=f"graph_view_{platform}",
            )
            graph_mode = (
                "largest_component"
                if graph_view == "Komponen terbesar"
                else "top_nodes"
            )
            st.pyplot(
                graph_figure(
                    result["graph"],
                    f"Jaringan Reply {label}",
                    mode=graph_mode,
                ),
                clear_figure=True,
            )
            st.caption(
                "Posisi dan jarak antarnode berasal dari algoritma layout visual, "
                "bukan ukuran jarak analitis."
            )
    with table_col:
        with st.container(border=True):
            st.markdown("**Node teratas**")
            top_nodes = result["actors"].copy()
            preferred = [
                "node_id",
                "node_type",
                "degree",
                "weighted_degree",
                "in_degree",
                "out_degree",
                "degree_centrality",
            ]
            visible_columns = [column for column in preferred if column in top_nodes.columns]
            st.dataframe(
                top_nodes[visible_columns].head(25),
                use_container_width=True,
                height=480,
                hide_index=True,
            )


# -----------------------------------------------------------------------------
# App layout
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="Analisis Reply Graph X dan Threads",
    page_icon="◍",
    layout="wide",
)

if "export_session_token" not in st.session_state:
    st.session_state["export_session_token"] = secrets.token_hex(16)

inject_css()
render_hero()
render_workflow_cards()

x_edges_upload = None
threads_edges_upload = None
x_raw_upload = None
threads_raw_upload = None
if "use_samples" not in st.session_state:
    st.session_state["use_samples"] = True
use_samples = st.session_state["use_samples"]

if not use_samples:
    st.markdown("### Unggah data penelitian")
    st.caption(
        "Mulai dari data postingan sebagai dataset awal, kemudian tambahkan data "
        "interaksi reply untuk membentuk graf."
    )

    st.markdown("#### Data Postingan")
    st.caption("Wajib. Digunakan sebagai dataset awal dan atribut node postingan.")
    post_columns = st.columns(2)
    with post_columns[0]:
        with st.container(border=True):
            st.markdown("**Postingan X (Twitter)**")
            x_raw_upload = st.file_uploader(
                "CSV postingan X",
                type=["csv"],
                key="x_raw_upload",
            )
    with post_columns[1]:
        with st.container(border=True):
            st.markdown("**Postingan Threads**")
            threads_raw_upload = st.file_uploader(
                "CSV postingan Threads",
                type=["csv"],
                key="threads_raw_upload",
            )

    st.markdown("#### Data Interaksi")
    st.caption("Unggah file reply hasil scraping untuk X dan Threads.")
    interaction_columns = st.columns(2)
    with interaction_columns[0]:
        with st.container(border=True):
            st.markdown("**X (Twitter)**")
            st.caption("Data reply X dalam format CSV.")
            x_edges_upload = st.file_uploader(
                "CSV interaksi X",
                type=["csv"],
                key="x_edges_upload",
            )
    with interaction_columns[1]:
        with st.container(border=True):
            st.markdown("**Threads**")
            st.caption("Data reply Threads dalam format CSV.")
            threads_edges_upload = st.file_uploader(
                "CSV interaksi Threads",
                type=["csv"],
                key="threads_edges_upload",
            )

st.markdown("### Jalankan analisis")
with st.container(border=True):
    control_columns = st.columns([1.5, 1])
    with control_columns[0]:
        st.markdown("**Pilih mode analisis**")
        use_samples = st.checkbox(
            "Gunakan data contoh",
            key="use_samples",
        )
        if use_samples:
            st.caption("Mode data contoh aktif. Dataset X dan Threads bawaan akan digunakan.")
        else:
            st.caption("Mode upload manual aktif. Pastikan empat file data sudah diunggah.")
    with control_columns[1]:
        st.markdown("**Mulai pemrosesan**")
        st.caption("Membentuk reply graph, menghitung SNA, dan menyiapkan proses GNN.")
        analyze_button = st.button(
            "Jalankan analisis",
            type="primary",
            use_container_width=True,
        )
    st.caption("Format relasi utama: user pembalas → post asal dengan relation=reply.")

if analyze_button:
    try:
        inputs = load_sample_inputs() if use_samples else load_uploaded_inputs(
            x_edges_upload,
            threads_edges_upload,
            x_raw_upload,
            threads_raw_upload,
        )
        with st.spinner("Membentuk reply graph dan menghitung metrik SNA..."):
            x_result = analyze_reply_platform(inputs["x_edges"], "x", inputs["x_raw"])
            results = {"x": x_result}

            if inputs["threads_edges"] is not None and not inputs["threads_edges"].empty:
                threads_result = analyze_reply_platform(
                    inputs["threads_edges"], "threads", inputs["threads_raw"]
                )
                results["threads"] = threads_result
                results["comparison"] = compare_summaries(
                    x_result["summary"], threads_result["summary"]
                )

            st.session_state["analysis_results"] = results
            export_zip, export_version, export_file_name = build_persistent_export(
                results,
                st.session_state["export_session_token"],
            )
            st.session_state["export_zip"] = export_zip
            st.session_state["export_version"] = export_version
            st.session_state["export_file_name"] = export_file_name
            st.toast("Analisis selesai. Hasil sudah siap dibaca.")
    except Exception as error:
        st.error(f"Analisis gagal: {error}")

results = st.session_state.get("analysis_results")
if not results:
    st.stop()

render_temporary_conclusion(results)
available_platforms = [platform for platform in ("x", "threads") if platform in results]

data_tab, sna_tab, gnn_tab, export_tab = st.tabs([
    "Data",
    "Analisis SNA",
    "GNN",
    "Ekspor",
])

with data_tab:
    st.markdown("### Data yang terbaca")
    st.caption("Bagian ini dipakai untuk mengecek hasil preprocessing sebelum masuk ke analisis.")
    for platform in available_platforms:
        label = "X (Twitter)" if platform == "x" else "Threads"
        result = results[platform]
        with st.container(border=True):
            st.markdown(f"#### {label}")
            col1, col2 = st.columns([.72, 1.28])
            with col1:
                st.markdown("**Laporan preprocessing**")
                st.json(result["report"], expanded=False)
            with col2:
                st.markdown("**Preview node dan edge**")
                node_tab, edge_tab = st.tabs(["Nodes", "Reply edges"])
                with node_tab:
                    node_view = st.radio(
                        "Tipe node",
                        ["Post", "User", "Semua"],
                        horizontal=True,
                        key=f"node_view_{platform}",
                    )
                    nodes = result["nodes"]
                    if node_view == "Post":
                        visible_nodes = nodes[nodes["node_type"] == "post"].copy()
                        visible_nodes["_like_sort"] = pd.to_numeric(
                            visible_nodes["like_count"], errors="coerce"
                        ).fillna(0)
                        visible_nodes = visible_nodes.sort_values(
                            "_like_sort", ascending=False
                        ).drop(columns="_like_sort")
                        visible_columns = [
                            "node_id", "original_id", "text", "created_at", "url",
                            "like_count", "reply_count", "repost_count", "quote_count",
                        ]
                        if platform == "x":
                            visible_columns.append("view_count")
                        else:
                            st.caption(
                                "Threads tidak menyediakan atribut view_count pada dataset postingan."
                            )
                    elif node_view == "User":
                        visible_nodes = nodes[nodes["node_type"] == "user"]
                        visible_columns = ["node_id", "username", "original_id", "platform"]
                    else:
                        visible_nodes = nodes
                        visible_columns = list(nodes.columns)
                    st.dataframe(
                        visible_nodes[visible_columns].head(100),
                        use_container_width=True,
                        height=360,
                        hide_index=True,
                    )
                with edge_tab:
                    st.dataframe(
                        result["edges"].head(100),
                        use_container_width=True,
                        height=360,
                        hide_index=True,
                    )

with sna_tab:
    st.markdown("### Analisis Social Network Analysis")
    if "comparison" in results:
        with st.container(border=True):
            st.caption(
                "Perbandingan karakteristik penyebaran isu berdasarkan SNA dan hasil "
                "Graph Neural Network. Nilai GNN tersedia setelah kedua model dilatih."
            )
            st.dataframe(
                compare_research_objective(results),
                use_container_width=True,
                hide_index=True,
            )
            with st.expander("Lihat seluruh metrik jaringan"):
                st.dataframe(
                    results["comparison"],
                    use_container_width=True,
                    hide_index=True,
                )
    else:
        st.markdown(
            """
            <div class="callout">
                <div class="mono" style="font-weight:600; margin-bottom:6px;">THREADS BELUM DIMASUKKAN</div>
                <div class="mini-muted">
                    Dashboard saat ini menampilkan analisis X saja. Setelah data Threads tersedia,
                    tabel perbandingan X vs Threads akan muncul otomatis.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for platform in available_platforms:
        show_platform_analysis(platform, results[platform])
        st.markdown("<br>", unsafe_allow_html=True)

with gnn_tab:
    st.markdown("### Pelatihan GNN")
    st.markdown(
        """
        <div class="callout">
            <div class="mono" style="font-weight:600; margin-bottom:6px;">APA YANG DILATIH?</div>
            <div class="mini-muted">
                Graph Autoencoder dilatih tanpa label untuk mempelajari struktur reply.
                Model mencoba membedakan edge asli dan edge palsu, lalu menghasilkan embedding node.
                Slider epoch mengatur jumlah putaran belajar model.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if not gnn_available():
        st.warning(
            "PyTorch/PyTorch Geometric belum tersedia. Pasang dependensi dengan "
            "`python -m pip install -r requirements.txt`."
        )

    settings_col, note_col = st.columns([.8, 1.2])
    with settings_col:
        epochs = st.slider("Jumlah epoch", min_value=50, max_value=1000, value=200, step=50)
    with note_col:
        st.markdown(
            f"""
            <div class="soft-card">
                <b>Rekomendasi:</b> 200 epoch untuk hasil analisis awal.<br>
                <span class="mini-muted">Nilai aktif sekarang: <b>{epochs}</b> putaran belajar.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for platform in available_platforms:
        label = "X (Twitter)" if platform == "x" else "Threads"
        with st.container(border=True):
            st.markdown(f"#### {label}")
            train_col, info_col = st.columns([.35, .65])
            with train_col:
                if st.button(
                    f"Latih GNN {label}",
                    key=f"train_{platform}",
                    disabled=not gnn_available(),
                    type="primary",
                    use_container_width=True,
                ):
                    try:
                        with st.spinner(f"Melatih GNN {label}..."):
                            results[platform]["gnn"] = train_graph_autoencoder_isolated(
                                results[platform]["graph"], epochs=epochs
                            )
                            st.session_state["analysis_results"] = results
                            export_zip, export_version, export_file_name = build_persistent_export(
                                results,
                                st.session_state["export_session_token"],
                            )
                            st.session_state["export_zip"] = export_zip
                            st.session_state["export_version"] = export_version
                            st.session_state["export_file_name"] = export_file_name
                            st.toast(f"GNN {label} selesai dilatih.")
                    except Exception as error:
                        st.error(f"Pelatihan {label} gagal: {error}")
            with info_col:
                st.caption(
                    "Output GNN berupa AUC, average precision, loss, dan embedding node. "
                    "Nilai ini bukan klasifikasi radikalisme, tetapi evaluasi rekonstruksi edge."
                )

            gnn_result = results[platform].get("gnn")
            if gnn_result is not None:
                metric_cols = st.columns(3)
                metric_cols[0].metric("AUC", f"{gnn_result.evaluation.get('auc', 0):.4f}")
                metric_cols[1].metric(
                    "Average Precision", f"{gnn_result.evaluation.get('average_precision', 0):.4f}"
                )
                metric_cols[2].metric("Embedding", f"{len(gnn_result.embeddings)} node")

                embed_col, loss_col = st.columns(2)
                with embed_col:
                    st.pyplot(
                        embedding_figure(
                            gnn_result.embeddings, f"Embedding node {label} (proyeksi PCA)"
                        ),
                        clear_figure=True,
                    )
                with loss_col:
                    loss_figure, loss_axis = plt.subplots(figsize=(8, 3))
                    loss_axis.plot(gnn_result.loss_history)
                    loss_axis.set_title(f"Loss rekonstruksi graf penuh - {label}")
                    loss_axis.set_xlabel("Epoch")
                    loss_axis.set_ylabel("Loss")
                    loss_figure.tight_layout()
                    st.pyplot(loss_figure, clear_figure=True)
                st.dataframe(
                    gnn_result.embeddings.head(50),
                    use_container_width=True,
                    hide_index=True,
                )

with export_tab:
    st.markdown("### Unduh hasil")
    st.markdown(
        """
        <div class="callout">
            <div class="mini-muted">
                Paket ZIP berisi nodes, reply edges, summary SNA, top nodes,
                dan hasil GNN bila model sudah dilatih.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    export_zip = st.session_state.get("export_zip")
    export_version = st.session_state.get("export_version")
    export_file_name = st.session_state.get("export_file_name")
    if export_zip is None or export_file_name is None:
        export_zip, export_version, export_file_name = build_persistent_export(
            results,
            st.session_state["export_session_token"],
        )
        st.session_state["export_zip"] = export_zip
        st.session_state["export_version"] = export_version
        st.session_state["export_file_name"] = export_file_name
    st.markdown(
        f'<a class="export-download" href="/app/static/{export_file_name}?v={export_version}" '
        f'download="{EXPORT_FILE_NAME}">Unduh seluruh hasil (.zip)</a>',
        unsafe_allow_html=True,
    )

st.markdown(
    "<div class='footer-note'>SISTEM ANALISIS REPLY GRAPH &middot; X &amp; THREADS &middot; SNA + GNN</div>",
    unsafe_allow_html=True,
)
