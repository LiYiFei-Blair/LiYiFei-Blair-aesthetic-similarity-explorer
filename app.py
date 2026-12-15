import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import base64
from io import BytesIO
from datetime import datetime
import html

import torch
import torchvision.models as models
from sklearn.metrics.pairwise import cosine_similarity
import streamlit.components.v1 as components

import itertools
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


# =========================
# Page config
# =========================

st.set_page_config(layout="wide", page_title="Aesthetic Similarity Explorer", page_icon="◆")

st.markdown("""
<style>
/* ==========================================================================
   AESTHETIC SIMILARITY EXPLORER — DESIGN SYSTEM
   Single consolidated stylesheet. Black & antique-gold gallery theme.
   ========================================================================== */

:root {
    /* Surfaces */
    --bg-deep:        #050403;
    --bg-main:        #0A0806;
    --bg-panel:       rgba(16, 13, 9, 0.70);
    --bg-panel-2:     rgba(10, 8, 6, 0.86);
    --bg-input:       rgba(28, 20, 11, 0.80);
    --bg-input-focus: rgba(33, 24, 12, 0.92);

    /* Gold accent ramp */
    --gold-50:  #FBEFD8;
    --gold-200: #EAD09B;
    --gold:     #D9A94E;
    --gold-600: #B9863A;
    --gold-line:      rgba(217, 169, 78, 0.40);
    --gold-line-soft: rgba(217, 169, 78, 0.20);
    --gold-wash:      rgba(217, 169, 78, 0.10);

    /* Text */
    --text-hi:     #F8F1E3;
    --text-body:   #E4D8C4;
    --text-muted:  #A79878;
    --text-faint:  rgba(228, 216, 196, 0.55);

    /* Structure */
    --line:        rgba(255, 255, 255, 0.08);
    --radius-sm:   10px;
    --radius-md:   16px;
    --radius-lg:   22px;
    --radius-xl:   28px;

    /* Shadows (elevation scale) */
    --shadow-1: 0 6px 16px rgba(0,0,0,0.28);
    --shadow-2: 0 16px 40px rgba(0,0,0,0.38);
    --shadow-3: 0 30px 80px rgba(0,0,0,0.50);

    /* Motion */
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
}

/* ---------- base ---------- */
html, body, .stApp, p, li, div, span, label, input, textarea, button {
    font-size: 14.5px !important;
}
.stApp { background: var(--bg-deep) !important; color: var(--text-body) !important; }

[data-testid="stMain"] {
    background:
        radial-gradient(circle at 16% 6%,  rgba(217,169,78,0.10) 0%, transparent 40%),
        radial-gradient(circle at 90% 18%, rgba(185,134,58,0.14) 0%, transparent 46%),
        radial-gradient(circle at 30% 90%, rgba(217,169,78,0.06) 0%, transparent 42%),
        linear-gradient(150deg, #030201 0%, #070503 45%, #170E05 100%) !important;
    position: relative;
}
[data-testid="stMain"]::before {
    content: "";
    position: fixed; inset: 0; pointer-events: none; z-index: 0;
    background-image:
        repeating-linear-gradient(0deg, rgba(255,255,255,0.012) 0px, transparent 1px, transparent 2px);
}

.block-container {
    background: transparent !important;
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1140px;
    position: relative;
    z-index: 1;
}

[data-testid="stAppViewContainer"], [data-testid="stMainBlockContainer"],
[data-testid="stVerticalBlock"], [data-testid="stHorizontalBlock"],
section.main, .main { background: transparent !important; }

header[data-testid="stHeader"] {
    background: rgba(5, 4, 2, 0.60) !important;
    border-bottom: 1px solid var(--line) !important;
    backdrop-filter: blur(20px);
}
[data-testid="stToolbar"] { background: transparent !important; }
[data-testid="stDecoration"] { display: none !important; }
[data-testid="collapsedControl"], [data-testid="stSidebarCollapseButton"] { display: none !important; }
*, *:focus, *:focus-visible, *:active { outline: none !important; -webkit-tap-highlight-color: transparent !important; }

/* ---------- typography ---------- */
h1, h2, h3, h4 { color: var(--text-hi) !important; letter-spacing: -0.02em; }
h1, h2 { font-family: Georgia, "Times New Roman", serif !important; }
h3, h4, p, li, div, span, label, input, textarea, button {
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif !important;
}
p, li, div, span, label { color: var(--text-body) !important; }
h1 { font-size: 2.6rem !important; line-height: 1.06 !important; }
h2 { font-size: 1.7rem !important; margin-top: 0.4rem !important; line-height: 1.2 !important; }
h3 { font-size: 1.02rem !important; }
a { color: var(--gold) !important; font-weight: 600; text-decoration: none !important; border-bottom: 1px solid var(--gold-line); }
a:hover { color: var(--gold-50) !important; border-color: var(--gold-50); }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(4,3,2,0.98), rgba(11,8,5,0.97)) !important;
    border-right: 1px solid var(--gold-line-soft) !important;
    box-shadow: 20px 0 48px rgba(0,0,0,0.40) !important;
}
section[data-testid="stSidebar"] * { color: var(--text-body) !important; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: var(--text-hi) !important; }
section[data-testid="stSidebar"] hr { border-top: 1px solid var(--gold-line-soft) !important; margin: 1.1rem 0 !important; }
section[data-testid="stSidebar"] .block-container { padding-top: 1.6rem; }

.sb-brand {
    display: flex; align-items: center; gap: 10px;
    padding: 2px 0 16px 0; margin-bottom: 4px;
    border-bottom: 1px solid var(--gold-line-soft);
}
.sb-brand-mark {
    width: 30px; height: 30px; border-radius: 9px;
    background: linear-gradient(135deg, var(--gold-200), var(--gold-600));
    display: flex; align-items: center; justify-content: center;
    color: #1A1103 !important; font-weight: 900; font-size: 0.95rem;
    box-shadow: var(--shadow-1);
    flex-shrink: 0;
}
.sb-brand-text b { color: var(--text-hi) !important; font-size: 0.86rem; display: block; line-height: 1.25; }
.sb-brand-text span { color: var(--text-muted) !important; font-size: 0.68rem; letter-spacing: 0.06em; text-transform: uppercase; }

.sb-label {
    color: var(--gold) !important;
    font-size: 0.68rem !important;
    font-weight: 800 !important;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    margin: 1.3rem 0 0.5rem 0 !important;
}

/* ---------- cards ---------- */
.custom-card, .hero-card, .mini-card, .highlight-box, .closing-card, .trace-strip {
    background: linear-gradient(155deg, rgba(20, 15, 9, 0.60), rgba(6, 5, 4, 0.52)) !important;
    border: 1px solid var(--gold-line-soft) !important;
    border-radius: var(--radius-lg) !important;
    box-shadow: var(--shadow-2) !important;
    color: var(--text-body) !important;
    backdrop-filter: blur(20px) saturate(125%);
    -webkit-backdrop-filter: blur(20px) saturate(125%);
}
.custom-card, .hero-card, .closing-card { padding: 26px 30px !important; margin-bottom: 1.5rem !important; }
.highlight-box { border-left: 3px solid var(--gold) !important; padding: 16px 20px !important; margin: 1rem 0 1.5rem 0 !important; border-radius: 0 var(--radius-md) var(--radius-md) 0 !important; }
.trace-strip { padding: 14px 18px !important; margin: 0 0 1.3rem 0 !important; }
.custom-card h1, .custom-card h2, .custom-card h3, .custom-card h4,
.hero-card h1, .hero-card h2, .hero-card h3, .hero-card h4,
.highlight-box strong, .closing-card h1, .closing-card h2, .closing-card h3,
.trace-strip strong { color: var(--text-hi) !important; }

/* ---------- buttons ---------- */
.stButton > button {
    background: linear-gradient(180deg, rgba(27, 22, 15, 0.80), rgba(11, 9, 6, 0.82)) !important;
    color: var(--text-hi) !important;
    border: 1px solid var(--gold-line-soft) !important;
    border-radius: var(--radius-sm) !important;
    padding: 0.55rem 0.9rem !important;
    font-weight: 650 !important;
    font-size: 0.86rem !important;
    min-height: 2.3rem !important;
    box-shadow: var(--shadow-1) !important;
    transition: transform 0.16s var(--ease), border-color 0.16s var(--ease), box-shadow 0.16s var(--ease), color 0.16s var(--ease) !important;
}
.stButton > button:hover {
    transform: translateY(-1px);
    border-color: var(--gold-line) !important;
    color: var(--gold-200) !important;
    box-shadow: var(--shadow-2) !important;
}
.stButton > button:active { transform: translateY(0px); }
.stButton > button[kind="primary"], button[data-testid="baseButton-primary"] {
    background: linear-gradient(135deg, var(--gold-50), var(--gold-600)) !important;
    color: #1A1103 !important;
    border-color: rgba(255,226,161,0.7) !important;
    font-weight: 780 !important;
}
.stButton > button[kind="primary"]:hover { filter: brightness(1.06); color: #1A1103 !important; }
[data-testid="stDownloadButton"] button {
    background: linear-gradient(180deg, rgba(24, 19, 12, 0.92), rgba(9, 7, 4, 0.95)) !important;
    color: var(--text-body) !important;
    border: 1px solid var(--gold-line) !important;
    border-radius: var(--radius-sm) !important;
    box-shadow: none !important;
}
[data-testid="stDownloadButton"] button:hover { border-color: var(--gold) !important; color: var(--gold-200) !important; }

/* ---------- inputs (single unified spec — no more duplicated overrides) ---------- */
.stTextInput input, .stTextArea textarea, textarea, input,
div[data-baseweb="input"], div[data-baseweb="input"] > div,
div[data-baseweb="base-input"], div[data-baseweb="base-input"] > div,
div[data-baseweb="textarea"], div[data-baseweb="textarea"] > div,
div[data-baseweb="select"], div[data-baseweb="select"] > div,
[data-testid="stFileUploader"] section, [data-testid="stNumberInput"] input {
    background: var(--bg-input) !important;
    border: 1px solid var(--gold-line-soft) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-hi) !important;
    box-shadow: none !important;
    outline: 0 !important;
    transition: border-color 0.15s var(--ease), background 0.15s var(--ease) !important;
}
.stTextInput input:focus, .stTextArea textarea:focus, textarea:focus, input:focus,
div[data-baseweb="input"]:focus-within, div[data-baseweb="base-input"]:focus-within,
div[data-baseweb="textarea"]:focus-within, div[data-baseweb="select"]:focus-within,
[data-testid="stFileUploader"] section:focus-within {
    background: var(--bg-input-focus) !important;
    border-color: var(--gold-line) !important;
    box-shadow: 0 0 0 3px var(--gold-wash) !important;
}
.stTextArea textarea, textarea { resize: none !important; }
.stTextInput input::placeholder, .stTextArea textarea::placeholder { color: var(--text-faint) !important; font-size: 0.9rem !important; }
[data-testid="InputInstructions"] { display: none !important; }
[data-testid="stFileUploader"], [data-testid="stFileUploader"] * { color: var(--text-body) !important; }
div[data-baseweb="select"] span, div[data-baseweb="select"] input { color: var(--text-hi) !important; }
div[data-baseweb="select"] svg { fill: var(--gold) !important; color: var(--gold) !important; }

/* dropdown portal */
body div[data-baseweb="popover"], body div[data-baseweb="popover"] > div,
body div[data-baseweb="menu"], body ul[role="listbox"] {
    background: #0C0904 !important;
    border: 1px solid var(--gold-line) !important;
    border-radius: var(--radius-sm) !important;
    box-shadow: var(--shadow-3) !important;
    color: var(--text-hi) !important;
}
body li[role="option"], body div[role="option"] { background: #0C0904 !important; color: var(--text-body) !important; }
body li[role="option"]:hover, body div[role="option"]:hover,
body li[aria-selected="true"], body div[aria-selected="true"] {
    background: var(--gold-wash) !important; color: var(--text-hi) !important;
}

/* slider / radio accents */
.stSlider [data-baseweb="slider"] div[role="slider"] { background-color: var(--gold) !important; border-color: var(--gold) !important; box-shadow: 0 0 0 5px var(--gold-wash) !important; }
input[type="radio"] { accent-color: var(--gold) !important; }
div[role="radiogroup"] label { color: var(--text-body) !important; }
div[role="radiogroup"] label:has(input:checked) p { color: var(--gold-200) !important; }

/* ---------- tables ---------- */
.dark-table { width: 100%; border-collapse: separate; border-spacing: 0; overflow: hidden; border: 1px solid var(--gold-line-soft); border-radius: var(--radius-md); background: rgba(10,8,6,0.62); box-shadow: var(--shadow-1); }
.dark-table th { background: var(--gold-wash); color: var(--gold) !important; text-align: left; padding: 10px 14px; font-weight: 750; font-size: 0.86rem; border-bottom: 1px solid var(--gold-line-soft); }
.dark-table td { color: var(--text-body) !important; padding: 9px 14px; font-size: 0.86rem; border-bottom: 1px solid rgba(255,255,255,0.06); }
.dark-table tr:last-child td { border-bottom: none; }
.dark-table tr:nth-child(even) td { background: rgba(255,255,255,0.02); }
.dark-table * { color: inherit !important; }

[data-testid="stDataFrame"] { background: rgba(10,8,6,0.66) !important; border: 1px solid var(--gold-line-soft) !important; border-radius: var(--radius-md) !important; overflow: hidden !important; box-shadow: var(--shadow-1) !important; }
[data-testid="stDataFrame"] * { color: var(--text-hi) !important; }

/* ---------- misc ---------- */
.stAlert { border-radius: var(--radius-md) !important; border: 1px solid var(--gold-line-soft) !important; background: rgba(10,8,6,0.70) !important; color: var(--text-body) !important; }
.stAlert * { color: var(--text-body) !important; }
hr { border: none !important; border-top: 1px solid var(--gold-line-soft) !important; margin: 1.8rem 0 !important; }
button[data-baseweb="tab"] { color: var(--text-muted) !important; font-weight: 700 !important; }
button[data-baseweb="tab"][aria-selected="true"] { color: var(--gold) !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: var(--text-faint) !important; font-size: 0.8rem !important; }
img { border-radius: var(--radius-sm) !important; }
[data-testid="stExpander"], [data-testid="stExpander"] details, [data-testid="stExpander"] summary {
    background: rgba(13,9,4,0.60) !important; color: var(--text-body) !important;
    border-color: var(--gold-line-soft) !important; border-radius: var(--radius-md) !important; box-shadow: none !important;
}
/* Fix: the global font-family override above breaks Streamlit's Material
   Symbols icon font (expander arrows, etc. are rendered as ligature text
   that needs that specific font to display as a glyph instead of raw
   words like "keyboard_arrow_down"). Exclude icon elements explicitly. */
[data-testid="stIconMaterial"],
[data-testid="stExpanderToggleIcon"],
span[data-testid^="stIcon"],
.material-icons,
.material-symbols-outlined,
.material-symbols-rounded {
    font-family: 'Material Symbols Rounded', 'Material Icons' !important;
    font-size: 1.1rem !important;
    color: var(--gold) !important;
}

/* ---------- layout rhythm ---------- */
[data-testid="stVerticalBlock"] { gap: 1.1rem !important; }
.element-container { margin-bottom: 0.3rem !important; }
.stTextInput, .stTextArea, .stSelectbox, .stSlider, .stRadio { margin-bottom: 0.7rem !important; }

/* ---------- sidebar status pill ---------- */
.sidebar-status { background: rgba(24,58,38,0.36); border: 1px solid rgba(126,172,112,0.32); color: #E6F2DA; border-radius: 11px; padding: 9px 12px; margin: 0.6rem 0 1.1rem 0; font-size: 0.80rem !important; display:flex; align-items:center; gap:8px; }
.sidebar-status.warn { background: rgba(82,52,12,0.38); border-color: var(--gold-line); color: #F5E4BD; }
.sidebar-status .dot { width:6px; height:6px; border-radius:50%; background:#7EAC70; flex-shrink:0; }
.sidebar-status.warn .dot { background: var(--gold); }

/* ---------- section headers ---------- */
.section-head { margin-top: 1.6rem; margin-bottom: 1.1rem; }
.section-head .kicker { display:flex; align-items:center; gap:8px; color: var(--gold) !important; font-size: 0.70rem !important; font-weight: 800; letter-spacing: 0.16em; text-transform: uppercase; margin-bottom: 6px; }
.section-head .kicker .num { display:inline-flex; align-items:center; justify-content:center; width:18px; height:18px; border-radius:50%; border:1px solid var(--gold-line); font-size:0.62rem !important; color: var(--gold) !important; }
.section-head h2 { margin: 0 0 4px 0 !important; }
.section-head .rule { height: 1px; background: linear-gradient(90deg, var(--gold) 0%, rgba(217,169,78,0.15) 45%, transparent 100%); margin-top: 10px; }

/* ---------- stepper navigation ---------- */
.stepper-wrap { margin: 0.2rem 0 1.6rem 0; }
.stepper-track { position: relative; height: 3px; background: rgba(255,255,255,0.07); border-radius: 3px; margin: 0 6px 14px 6px; overflow: hidden; }
.stepper-fill { position: absolute; left:0; top:0; bottom:0; background: linear-gradient(90deg, var(--gold-600), var(--gold-200)); border-radius: 3px; transition: width 0.3s var(--ease); }
.stepper-meta { display:flex; justify-content: space-between; align-items:baseline; margin: 0 2px 10px 2px; }
.stepper-meta .stage { color: var(--text-hi) !important; font-family: Georgia, serif !important; font-size: 1.15rem !important; }
.stepper-meta .count { color: var(--text-muted) !important; font-size: 0.78rem !important; letter-spacing: 0.05em; }

/* ---------- method identity chips ---------- */
.method-chip { display:inline-flex; align-items:center; gap:7px; padding: 5px 11px; border-radius: 999px; font-size: 0.72rem !important; font-weight: 750; margin-bottom: 0.6rem; border: 1px solid; }
.method-chip.colour   { background: rgba(214,120,90,0.12);  border-color: rgba(214,120,90,0.38);  color: #E3A98F !important; }
.method-chip.pixel    { background: rgba(99,150,196,0.12);  border-color: rgba(99,150,196,0.38);  color: #9FC1E0 !important; }
.method-chip.cnn      { background: rgba(129,168,110,0.12); border-color: rgba(129,168,110,0.38); color: #A8CB94 !important; }
.method-chip.lens     { background: var(--gold-wash);       border-color: var(--gold-line);       color: var(--gold-200) !important; }
.method-chip .dot { width:6px; height:6px; border-radius:50%; background: currentColor; }

/* ---------- empty states ---------- */
.empty-state { text-align:center; padding: 44px 24px; border: 1px dashed var(--gold-line-soft); border-radius: var(--radius-lg); background: rgba(255,255,255,0.015); }
.empty-state .glyph { font-size: 1.7rem; color: var(--gold) !important; margin-bottom: 10px; }
.empty-state .title { color: var(--text-hi) !important; font-weight: 700; font-size: 0.98rem !important; margin-bottom: 4px; }
.empty-state .sub { color: var(--text-muted) !important; font-size: 0.84rem !important; max-width: 420px; margin: 0 auto; }

/* ---------- footer ---------- */
.app-footer { margin-top: 3rem; padding-top: 1.6rem; border-top: 1px solid var(--gold-line-soft); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }
.app-footer .brand { display:flex; align-items:center; gap:9px; }
.app-footer .brand .mark { width:22px; height:22px; border-radius:6px; background: linear-gradient(135deg, var(--gold-200), var(--gold-600)); display:flex; align-items:center; justify-content:center; color:#1A1103 !important; font-weight:900; font-size:0.72rem; }
.app-footer .brand b { color: var(--text-hi) !important; font-size: 0.82rem; }
.app-footer .meta { color: var(--text-faint) !important; font-size: 0.74rem !important; letter-spacing: 0.02em; }

/* ---------- non-clickable image figures ---------- */
.nonclick-figure { margin: 0 0 0.7rem 0; padding: 0; }
.nonclick-img {
    display: block; max-width: 100%; height: auto;
    border-radius: var(--radius-md);
    border: 1px solid var(--gold-line-soft);
    box-shadow: var(--shadow-2);
    pointer-events: none; user-select: none;
    transition: box-shadow 0.2s var(--ease);
}
.nonclick-caption { margin-top: 0.4rem; text-align:center; font-size: 0.8rem !important; color: var(--text-faint) !important; }

.report-preview {
    background: rgba(9,6,3,0.78); border: 1px solid var(--gold-line-soft); border-radius: var(--radius-md);
    padding: 16px 18px; margin: 0.8rem 0 1.3rem 0; max-height: 320px; overflow-y: auto; color: var(--text-body);
}
.report-preview pre { white-space: pre-wrap; word-break: break-word; color: var(--text-body) !important; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important; font-size: 0.78rem !important; line-height: 1.5 !important; margin:0 !important; }

/* ---------- landing hero ---------- */
.landing-hero { display:grid; grid-template-columns:minmax(0,0.92fr) minmax(0,1.08fr); gap:26px; align-items:stretch; margin-top:0.4rem; margin-bottom:1.6rem; }
.landing-copy, .landing-gallery { min-height:540px; border-radius:var(--radius-xl); border:1px solid var(--gold-line-soft); background:linear-gradient(155deg, rgba(14,10,6,0.92), rgba(4,3,2,0.90)); box-shadow: var(--shadow-3); overflow:hidden; }
.landing-copy { padding:50px 46px; position:relative; display:flex; flex-direction:column; justify-content:center; }
.landing-copy:after { content:""; position:absolute; inset:auto 40px 34px 40px; height:1px; background: linear-gradient(90deg, var(--gold), transparent); }
.landing-kicker { display:flex; align-items:center; gap:8px; color: var(--gold) !important; font-size: 0.68rem !important; letter-spacing:0.20em; text-transform:uppercase; font-weight:800; margin-bottom:26px; }
.landing-kicker .dash { width:22px; height:1px; background: var(--gold); display:inline-block; }
.landing-title { color: var(--text-hi) !important; font-family: Georgia, "Times New Roman", serif !important; font-size: clamp(2.5rem, 4.4vw, 4.1rem) !important; line-height: 1.04 !important; letter-spacing:-0.02em !important; font-weight: 400 !important; margin:0 0 22px 0 !important; }
.landing-title em { color: var(--gold) !important; font-style: italic !important; }
.landing-subtitle { color: var(--text-body) !important; font-size:0.94rem !important; line-height:1.75 !important; max-width:560px; margin:0 0 26px 0 !important; }
.landing-tag-row { display:flex; flex-wrap:wrap; gap:9px; margin-top:2px; }
.landing-tag { display:inline-block; color: var(--gold-200) !important; background: var(--gold-wash); border:1px solid var(--gold-line-soft); border-radius:999px; padding:7px 12px; font-size:0.66rem !important; font-weight:700; }
.landing-gallery { padding:18px; background: radial-gradient(circle at 72% 14%, rgba(217,169,78,0.13), transparent 36%), linear-gradient(155deg, rgba(18,13,7,0.88), rgba(4,3,2,0.92)); }
.landing-image-grid { display:grid; grid-template-columns:repeat(6,1fr); grid-auto-rows:92px; gap:11px; }
.landing-image-tile { position:relative; overflow:hidden; border-radius:15px; border:1px solid var(--gold-line-soft); background:rgba(255,255,255,0.03); display:block; text-decoration:none !important; cursor:zoom-in; transition: transform .2s var(--ease), border-color .2s var(--ease), filter .2s var(--ease); }
.landing-image-tile:hover { transform: translateY(-2px); border-color: var(--gold-line); filter: brightness(1.08); }
.landing-image-tile.big { grid-column: span 3; grid-row: span 3; }
.landing-image-tile.tall { grid-column: span 2; grid-row: span 2; }
.landing-image-tile.wide { grid-column: span 4; grid-row: span 1; }
.landing-image-tile.small { grid-column: span 2; grid-row: span 1; }
.landing-image-tile img { width:100%; height:100%; object-fit:cover; display:block; filter: brightness(0.80) saturate(0.96) contrast(1.05); border:none !important; border-radius:0 !important; }
.tile-caption { position:absolute; left:0; right:0; bottom:0; padding:8px 9px; background: linear-gradient(180deg, transparent, rgba(0,0,0,0.80)); color: rgba(248,241,227,0.9) !important; font-size:0.62rem !important; line-height:1.25 !important; font-weight:650; }
.landing-metrics { display:grid; grid-template-columns:repeat(3,1fr); gap:11px; margin-top:13px; }
.landing-metric { padding:12px 12px; border-radius:14px; border:1px solid var(--gold-line-soft); background: rgba(6,4,2,0.66); text-align:center; }
.landing-metric b { display:block; color: var(--gold) !important; font-size:1.14rem !important; line-height:1; margin-bottom:5px; font-family: Georgia, serif !important; }
.landing-metric span { color: var(--text-faint) !important; font-size:0.66rem !important; letter-spacing:0.02em; }
@media (max-width:900px) { .landing-hero { grid-template-columns:1fr; } .landing-copy, .landing-gallery { min-height:auto; } }

.site-section-card { margin: 1.1rem 0 1.4rem 0; padding: 22px 24px; border-radius: var(--radius-lg); background: rgba(10,7,3,0.66); border: 1px solid var(--gold-line-soft); }
.site-section-card h3 { margin-top: 0 !important; color: var(--text-hi) !important; }

/* ---------- mini-grid step cards (Opening page "01/02/03") ---------- */
.mini-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 20px;
    margin: 1.6rem 0 2.0rem 0;
}
.mini-card {
    padding: 30px 26px 28px 26px !important;
    min-height: 190px;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
    position: relative;
    transition: transform 0.2s var(--ease), border-color 0.2s var(--ease), box-shadow 0.2s var(--ease);
}
.mini-card:hover {
    transform: translateY(-3px);
    border-color: var(--gold-line) !important;
    box-shadow: var(--shadow-3) !important;
}
.mini-card .mini-step {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 30px; height: 30px;
    border-radius: 50%;
    border: 1px solid var(--gold-line);
    color: var(--gold) !important;
    font-family: Georgia, serif !important;
    font-size: 0.85rem !important;
    font-weight: 700;
    margin-bottom: 16px;
}
.mini-card h4 {
    color: var(--text-hi) !important;
    font-size: 1.0rem !important;
    font-weight: 700 !important;
    line-height: 1.35 !important;
    margin: 0 0 10px 0 !important;
}
.mini-card p {
    color: var(--text-muted) !important;
    font-size: 0.88rem !important;
    line-height: 1.65 !important;
    margin: 0 !important;
}
@media (max-width: 900px) {
    .mini-grid { grid-template-columns: 1fr; gap: 14px; }
}

.archive-detail-panel { margin:1.2rem 0 1.9rem 0; padding:24px; border-radius:var(--radius-lg); border:1px solid var(--gold-line); background:linear-gradient(150deg, rgba(15,10,5,0.92), rgba(5,4,3,0.86)); box-shadow: var(--shadow-2); }
.archive-detail-title { color: var(--text-hi) !important; font-size:1.1rem !important; line-height:1.4 !important; font-weight:780; margin-bottom:0.4rem; }
.archive-detail-meta { color: var(--text-body) !important; font-size:0.82rem !important; line-height:1.65 !important; }
.archive-detail-note { color: var(--text-muted) !important; font-size:0.78rem !important; line-height:1.6 !important; margin-top:10px; }
.detail-chip-row { display:flex; flex-wrap:wrap; gap:8px; margin-top:14px; }
.detail-chip { border:1px solid var(--gold-line-soft); background: var(--gold-wash); color: var(--gold-200) !important; padding:6px 10px; border-radius:999px; font-size:0.64rem !important; font-weight:700; }

/* ---------- artwork result cards ---------- */
.result-card-title { font-family: Georgia, "Times New Roman", serif; font-size: 1.0rem; font-weight: 700; line-height: 1.3; color: var(--text-hi) !important; margin-top: 0.55rem; margin-bottom: 0.3rem; }
.result-card-date { font-size: 0.82rem; color: var(--text-muted) !important; margin-bottom: 0.4rem; }
.result-card-score { display:inline-block; margin: 0.2rem 0 0.55rem 0; padding: 4px 10px; background: var(--gold-wash); border: 1px solid var(--gold-line-soft); color: var(--text-hi) !important; border-radius: 999px; font-size: 0.78rem; font-weight: 700; }

@media (max-width: 900px) { .landing-hero { grid-template-columns: 1fr; } }
</style>
""", unsafe_allow_html=True)

# =========================
# Paths
# =========================

DATASET_DIR = Path("rijksmuseum_dutch_paintings_genre_dataset")
FEATURE_DIR = DATASET_DIR / "features"

CSV_PATH = DATASET_DIR / "metadata_with_basic_features.csv"
DATASET_PREVIEW_PATH = DATASET_DIR / "dataset_preview.jpg"

FEATURE_SPACE_DIR = DATASET_DIR / "feature_space_maps"

FEATURE_SPACE_PATHS = {
    "Colour feature space": FEATURE_SPACE_DIR / "feature_space_colour_features.png",
    "Pixel-level feature space": FEATURE_SPACE_DIR / "feature_space_pixel_level_features.png",
    "CNN embedding feature space": FEATURE_SPACE_DIR / "feature_space_cnn_embeddings_resnet18.png",
}



COLOUR_FEATURE_PATH = FEATURE_DIR / "colour_features.npy"
PIXEL_FEATURE_PATH = FEATURE_DIR / "pixel_features.npy"
CNN_FEATURE_PATH = FEATURE_DIR / "cnn_features_resnet18.npy"



# =========================
# Load data
# =========================

@st.cache_data
def load_metadata():
    return pd.read_csv(CSV_PATH)


@st.cache_data
def load_features():
    return {
        "Colour features": np.load(COLOUR_FEATURE_PATH),
        "Pixel-level features": np.load(PIXEL_FEATURE_PATH),
        "CNN embeddings": np.load(CNN_FEATURE_PATH),
    }



def load_image(path):
    return Image.open(path).convert("RGB")


def extract_colour_feature_from_image(image, bins=8):
    """
    Extract RGB colour histogram features from a PIL image.
    Output shape: (1, 24)
    """
    image = image.convert("RGB")
    arr = np.array(image)

    hist_r, _ = np.histogram(arr[:, :, 0], bins=bins, range=(0, 256), density=True)
    hist_g, _ = np.histogram(arr[:, :, 1], bins=bins, range=(0, 256), density=True)
    hist_b, _ = np.histogram(arr[:, :, 2], bins=bins, range=(0, 256), density=True)

    feature = np.concatenate([hist_r, hist_g, hist_b])
    return feature.reshape(1, -1)


def extract_pixel_feature_from_image(image, size=(64, 64)):
    """
    Extract flattened pixel-level features from a PIL image.
    Output shape should match database pixel features: (1, 12288)
    """
    image = image.convert("RGB")
    image = image.resize(size)
    arr = np.array(image).astype("float32") / 255.0
    feature = arr.flatten()
    return feature.reshape(1, -1)


@st.cache_resource
def load_resnet18_feature_extractor():
    """
    Load pretrained ResNet18 and remove the final classification layer.
    """
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    return model


@st.cache_resource
def load_resnet18_transform():
    """
    Load the default image preprocessing transform for ResNet18.
    """
    weights = models.ResNet18_Weights.DEFAULT
    return weights.transforms()


def extract_cnn_feature_from_image(image):
    """
    Extract a 512-dimensional CNN embedding from a PIL image.
    Output shape: (1, 512)
    """
    image = image.convert("RGB")
    model = load_resnet18_feature_extractor()
    transform = load_resnet18_transform()

    input_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        feature = model(input_tensor).numpy()

    return feature


# =========================
# Similarity functions
# =========================

def cosine_similarity(query_vector, feature_matrix):
    query_norm = np.linalg.norm(query_vector)
    matrix_norms = np.linalg.norm(feature_matrix, axis=1)

    denominator = query_norm * matrix_norms
    denominator[denominator == 0] = 1e-8

    similarities = np.dot(feature_matrix, query_vector) / denominator
    return similarities


def get_top_k(features, query_index, top_k):
    similarities = cosine_similarity(features[query_index], features)
    similarities[query_index] = -1

    top_indices = np.argsort(similarities)[::-1][:top_k]
    top_scores = similarities[top_indices]

    return top_indices, top_scores

def get_top_k_from_external_query(query_feature, database_features, top_k=5):
    """
    Retrieve top K similar artworks from database features
    using an external uploaded image feature.
    """
    query_vector = query_feature.reshape(-1)

    similarities = cosine_similarity(query_vector, database_features)
    top_indices = np.argsort(similarities)[::-1][:top_k]
    top_scores = similarities[top_indices]

    return top_indices, top_scores



# =========================
# Aesthetic feature experiments
# =========================

AESTHETIC_FEATURE_COLUMNS = [
    "brightness",
    "contrast",
    "saturation",
    "warmth",
    "darkness_ratio",
    "edge_density",
    "texture_roughness",
    "horizontal_energy",
    "vertical_energy",
    "directional_balance",
    "visual_density",
]

AESTHETIC_DIMENSIONS = {
    "Atmosphere": ["brightness", "contrast", "saturation", "warmth", "darkness_ratio"],
    "Texture / Brushwork": ["edge_density", "texture_roughness", "visual_density"],
    "Visual Rhythm": ["horizontal_energy", "vertical_energy", "directional_balance", "visual_density"],
    "Visual Temperament": AESTHETIC_FEATURE_COLUMNS,
}


def extract_aesthetic_feature_dict_from_image(image, size=(128, 128)):
    """
    Extract interpretable low-level features as computational proxies for
    atmosphere, brushwork/texture, visual rhythm and visual temperament.

    These are not objective measurements of artistic meaning. They are designed
    as experimental proxies that can be compared and reflected on in the interface.
    """
    image = image.convert("RGB").resize(size)
    arr = np.asarray(image).astype("float32") / 255.0

    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]
    gray = (0.299 * r + 0.587 * g + 0.114 * b)

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    max_channel = np.max(arr, axis=2)
    min_channel = np.min(arr, axis=2)
    saturation = float(np.mean((max_channel - min_channel) / (max_channel + 1e-8)))
    warmth = float(np.mean((r - b + 1.0) / 2.0))
    darkness_ratio = float(np.mean(gray < 0.28))

    grad_y, grad_x = np.gradient(gray)
    horizontal_energy = float(np.mean(np.abs(grad_y)))
    vertical_energy = float(np.mean(np.abs(grad_x)))
    edge_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
    edge_density = float(np.mean(edge_mag))
    visual_density = float(np.mean(edge_mag > 0.06))
    directional_balance = float(vertical_energy / (horizontal_energy + vertical_energy + 1e-8))

    laplacian = (
        -4 * gray
        + np.roll(gray, 1, axis=0)
        + np.roll(gray, -1, axis=0)
        + np.roll(gray, 1, axis=1)
        + np.roll(gray, -1, axis=1)
    )
    texture_roughness = float(np.var(laplacian))

    return {
        "brightness": brightness,
        "contrast": contrast,
        "saturation": saturation,
        "warmth": warmth,
        "darkness_ratio": darkness_ratio,
        "edge_density": edge_density,
        "texture_roughness": texture_roughness,
        "horizontal_energy": horizontal_energy,
        "vertical_energy": vertical_energy,
        "directional_balance": directional_balance,
        "visual_density": visual_density,
    }


# =========================
# Mediation visualisation
# ("How the algorithm sees this image" — makes the computational
# translation of a query image visible, rather than only its downstream
# effect on retrieval. This is the direct evidentiary basis for any
# argument that machine vision *mediates* aesthetic similarity, rather
# than neutrally revealing it.)
# =========================

MPL_BG = "#0A0806"
MPL_PANEL = "#120D08"
MPL_GOLD = "#D9A94E"
MPL_GOLD_SOFT = "#EAD09B"
MPL_TEXT = "#E4D8C4"
MPL_GRID = "#332A1C"


def _style_mpl_axes(ax, fig):
    fig.patch.set_facecolor(MPL_BG)
    ax.set_facecolor(MPL_PANEL)
    for spine in ax.spines.values():
        spine.set_color(MPL_GRID)
    ax.tick_params(colors=MPL_TEXT, labelsize=8)
    ax.xaxis.label.set_color(MPL_TEXT)
    ax.yaxis.label.set_color(MPL_TEXT)
    ax.title.set_color(MPL_GOLD_SOFT)
    ax.grid(True, color=MPL_GRID, linewidth=0.6, alpha=0.6)


def render_colour_histogram_chart(image, bins=32):
    """
    Render a dark-themed per-channel RGB histogram for the query image.
    This exposes the exact statistical object that 'Colour features'
    reduces the image to, rather than leaving it implicit.
    """
    arr = np.array(image.convert("RGB"))
    fig, ax = plt.subplots(figsize=(5.6, 3.2), dpi=150)
    _style_mpl_axes(ax, fig)

    channel_colors = {"Red": "#E27D5A", "Green": "#7EAC70", "Blue": "#6396C4"}
    for i, (name, colour) in enumerate(channel_colors.items()):
        hist, edges = np.histogram(arr[:, :, i], bins=bins, range=(0, 256), density=True)
        centers = (edges[:-1] + edges[1:]) / 2
        ax.plot(centers, hist, color=colour, linewidth=1.6, label=name, alpha=0.95)
        ax.fill_between(centers, hist, color=colour, alpha=0.12)

    ax.set_xlim(0, 255)
    ax.set_xlabel("Pixel intensity (0–255)")
    ax.set_ylabel("Density")
    ax.set_title("Colour histogram — what 'Colour features' retains")
    legend = ax.legend(frameon=False, fontsize=8, labelcolor=MPL_TEXT, loc="upper right")

    buffer = BytesIO()
    fig.tight_layout()
    fig.savefig(buffer, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def render_edge_magnitude_map(image, size=(360, 360)):
    """
    Render the gradient-magnitude ('edge') map used as the basis for the
    texture/brushwork proxy. This is the visual residue that 'Pixel-level'
    and 'Texture / Brushwork' methods are sensitive to — largely invisible
    to a viewer just looking at the similarity results.
    """
    gray_image = image.convert("L").resize(size)
    arr = np.asarray(gray_image).astype("float32") / 255.0
    grad_y, grad_x = np.gradient(arr)
    edge_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
    edge_mag = edge_mag / (edge_mag.max() + 1e-8)

    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=150)
    fig.patch.set_facecolor(MPL_BG)
    ax.set_facecolor(MPL_BG)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "gold_edges", ["#050403", "#4A3216", "#D9A94E", "#FBEFD8"]
    )
    ax.imshow(edge_mag, cmap=cmap)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    buffer = BytesIO()
    fig.tight_layout(pad=0)
    fig.savefig(buffer, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def show_mediation_panel(image):
    """
    Display the intermediate computational representations of the query
    image side by side with the original — the visual evidence that
    different algorithmic lenses discard different information before
    a single similarity score is ever computed.
    """
    st.markdown(
        """
        <div class="highlight-box">
            <strong>How the algorithm sees this image</strong><br>
            A similarity score is the end point of a translation. Before any comparison happens,
            the image is reduced to one of these intermediate representations — each one keeps
            some information and discards the rest. This is where mediation actually happens.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_orig, col_hist, col_edge = st.columns(3)
    with col_orig:
        display_pil_image_nonclickable(image, caption="Original image", max_width=420)
    with col_hist:
        hist_img = render_colour_histogram_chart(image)
        display_pil_image_nonclickable(hist_img, caption="Colour proxy — RGB histogram", max_width=420)
    with col_edge:
        edge_img = render_edge_magnitude_map(image)
        display_pil_image_nonclickable(edge_img, caption="Texture proxy — gradient magnitude map", max_width=420)

    st.caption(
        "The colour histogram is the exact object 'Colour features' compares. The gradient map "
        "is the exact object 'edge density' and 'texture roughness' are computed from. Notice how "
        "much of the image — subject matter, brushwork intent, composition — is not represented "
        "in either. That gap is the mediation this prototype is trying to make visible."
    )


@st.cache_data(show_spinner=False)
def load_aesthetic_feature_table(image_paths):
    """
    Load precomputed aesthetic proxy features from disk.
    Important for GitHub/deployment: this function does NOT auto-compute on startup,
    so the app opens immediately if the cache is missing.
    """
    cache_path = FEATURE_DIR / "aesthetic_proxy_features.csv"
    image_paths = [str(path) for path in image_paths]

    if not cache_path.exists():
        return None

    try:
        cached_df = pd.read_csv(cache_path)
        required_columns = ["local_path"] + AESTHETIC_FEATURE_COLUMNS
        has_required_columns = all(col in cached_df.columns for col in required_columns)
        same_length = len(cached_df) == len(image_paths)

        if has_required_columns and same_length:
            cached_paths = cached_df["local_path"].astype(str).tolist()
            if cached_paths == image_paths:
                return cached_df[AESTHETIC_FEATURE_COLUMNS]
    except Exception:
        return None

    return None


def build_aesthetic_feature_cache(image_paths):
    """
    Build/rebuild the feature cache only when the user clicks the sidebar button.
    This prevents teachers from waiting during first page load.
    """
    cache_path = FEATURE_DIR / "aesthetic_proxy_features.csv"
    image_paths = [str(path) for path in image_paths]
    rows = []
    progress = st.progress(0, text="Building aesthetic proxy feature cache...")

    for i, path in enumerate(image_paths):
        try:
            image = Image.open(path).convert("RGB")
            feature_dict = extract_aesthetic_feature_dict_from_image(image)
        except Exception:
            feature_dict = {col: 0.0 for col in AESTHETIC_FEATURE_COLUMNS}
        feature_dict["local_path"] = path
        rows.append(feature_dict)
        progress.progress((i + 1) / len(image_paths), text=f"Building feature cache {i + 1}/{len(image_paths)}")

    feature_df = pd.DataFrame(rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    feature_df[["local_path"] + AESTHETIC_FEATURE_COLUMNS].to_csv(cache_path, index=False)
    progress.empty()
    return feature_df[AESTHETIC_FEATURE_COLUMNS]


def standardize_feature_matrix(matrix):
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std[std == 0] = 1e-8
    return (matrix - mean) / std, mean, std


def standardize_query_vector(query_vector, mean, std):
    return (query_vector - mean) / std


def get_top_k_from_aesthetic_subset(query_raw, matrix_raw, columns, top_k=5, exclude_index=None):
    column_indices = [AESTHETIC_FEATURE_COLUMNS.index(col) for col in columns]
    matrix_subset = matrix_raw[:, column_indices]
    query_subset = query_raw[column_indices]

    matrix_norm, mean, std = standardize_feature_matrix(matrix_subset)
    query_norm = standardize_query_vector(query_subset, mean, std)

    similarities = cosine_similarity(query_norm, matrix_norm)
    if exclude_index is not None:
        similarities[exclude_index] = -1

    top_indices = np.argsort(similarities)[::-1][:top_k]
    top_scores = similarities[top_indices]
    return top_indices, top_scores


def get_top_k_custom_aesthetic_lens(
    query_aesthetic_raw,
    aesthetic_matrix_raw,
    query_cnn_vector,
    cnn_matrix,
    top_k=5,
    exclude_index=None,
    atmosphere_weight=0.25,
    texture_weight=0.25,
    rhythm_weight=0.20,
    cnn_weight=0.30,
):
    weights = np.array([atmosphere_weight, texture_weight, rhythm_weight, cnn_weight], dtype="float32")
    if weights.sum() == 0:
        weights = np.array([0.25, 0.25, 0.20, 0.30], dtype="float32")
    weights = weights / weights.sum()

    atmosphere_indices, atmosphere_scores = get_top_k_from_aesthetic_subset(
        query_aesthetic_raw,
        aesthetic_matrix_raw,
        AESTHETIC_DIMENSIONS["Atmosphere"],
        top_k=len(aesthetic_matrix_raw),
        exclude_index=exclude_index,
    )
    texture_indices, texture_scores = get_top_k_from_aesthetic_subset(
        query_aesthetic_raw,
        aesthetic_matrix_raw,
        AESTHETIC_DIMENSIONS["Texture / Brushwork"],
        top_k=len(aesthetic_matrix_raw),
        exclude_index=exclude_index,
    )
    rhythm_indices, rhythm_scores = get_top_k_from_aesthetic_subset(
        query_aesthetic_raw,
        aesthetic_matrix_raw,
        AESTHETIC_DIMENSIONS["Visual Rhythm"],
        top_k=len(aesthetic_matrix_raw),
        exclude_index=exclude_index,
    )

    atmosphere_full = np.zeros(len(aesthetic_matrix_raw))
    texture_full = np.zeros(len(aesthetic_matrix_raw))
    rhythm_full = np.zeros(len(aesthetic_matrix_raw))
    atmosphere_full[atmosphere_indices] = atmosphere_scores
    texture_full[texture_indices] = texture_scores
    rhythm_full[rhythm_indices] = rhythm_scores

    cnn_scores = cosine_similarity(query_cnn_vector.reshape(-1), cnn_matrix)
    if exclude_index is not None:
        cnn_scores[exclude_index] = -1

    combined_scores = (
        weights[0] * atmosphere_full
        + weights[1] * texture_full
        + weights[2] * rhythm_full
        + weights[3] * cnn_scores
    )

    top_indices = np.argsort(combined_scores)[::-1][:top_k]
    top_scores = combined_scores[top_indices]
    return top_indices, top_scores


def describe_aesthetic_profile(feature_dict):
    brightness = feature_dict["brightness"]
    contrast = feature_dict["contrast"]
    saturation = feature_dict["saturation"]
    warmth = feature_dict["warmth"]
    edge_density = feature_dict["edge_density"]
    texture = feature_dict["texture_roughness"]
    visual_density = feature_dict["visual_density"]
    direction = feature_dict["directional_balance"]

    return {
        "Atmosphere": "bright" if brightness > 0.58 else "dark" if brightness < 0.38 else "middle-toned",
        "Temperature": "warm" if warmth > 0.53 else "cool" if warmth < 0.47 else "balanced",
        "Colour intensity": "saturated" if saturation > 0.32 else "muted",
        "Contrast": "high contrast" if contrast > 0.24 else "soft contrast",
        "Texture / brushwork proxy": "active / rough" if texture > 0.006 or edge_density > 0.055 else "smooth / quiet",
        "Visual rhythm": "dense / energetic" if visual_density > 0.23 else "sparse / calm",
        "Directional tendency": "vertical tension" if direction > 0.57 else "horizontal flow" if direction < 0.43 else "balanced movement",
    }


def render_dark_table(dataframe):
    """Render a small dataframe as a styled dark HTML table instead of Streamlit's white table."""
    safe_df = dataframe.copy()
    html = safe_df.to_html(index=False, escape=True, classes="dark-table")
    st.markdown(html, unsafe_allow_html=True)


def show_aesthetic_profile(feature_dict):
    profile = describe_aesthetic_profile(feature_dict)
    render_dark_table(
        pd.DataFrame(
            {
                "Aesthetic dimension": list(profile.keys()),
                "Interpretive reading": list(profile.values()),
            }
        )
    )


def show_feature_metric_table(query_raw):
    metric_names = [
        "brightness",
        "contrast",
        "saturation",
        "warmth",
        "darkness_ratio",
        "edge_density",
        "texture_roughness",
        "directional_balance",
        "visual_density",
    ]
    render_dark_table(
        pd.DataFrame(
            {
                "Computed proxy": metric_names,
                "Value": [round(float(query_raw[AESTHETIC_FEATURE_COLUMNS.index(name)]), 4) for name in metric_names],
            }
        )
    )


def show_dimension_matches(title, description, columns, query_raw, matrix_raw, top_k=3, exclude_index=None):
    st.markdown(f"### {title}")
    st.write(description)
    indices, scores = get_top_k_from_aesthetic_subset(
        query_raw,
        matrix_raw,
        columns,
        top_k=top_k,
        exclude_index=exclude_index,
    )
    cols = st.columns(top_k)
    for col, idx, score in zip(cols, indices, scores):
        with col:
            show_artwork_card(df, idx, score, title)
    return indices, scores

def calculate_method_overlap(results_dict):
    """
    Calculate overlap between recommendation sets from different methods.
    """
    method_names = list(results_dict.keys())
    overlap_rows = []

    for i in range(len(method_names)):
        for j in range(i + 1, len(method_names)):
            method_a = method_names[i]
            method_b = method_names[j]

            set_a = set(results_dict[method_a][0])
            set_b = set(results_dict[method_b][0])

            overlap_count = len(set_a.intersection(set_b))
            overlap_ratio = overlap_count / len(set_a) if len(set_a) > 0 else 0

            overlap_rows.append({
                "Method pair": f"{method_a} vs {method_b}",
                "Shared recommendations": overlap_count,
                "Overlap ratio": round(overlap_ratio, 2),
            })

    return pd.DataFrame(overlap_rows)    


# =========================
# Dataset-wide batch overlap analysis
#
# The single-query overlap table on "Compare Results" is a demonstration,
# not evidence: it shows divergence for one image. This section runs the
# same overlap computation across a sample of query images and aggregates
# it, so a claim like "these algorithmic lenses systematically diverge"
# is backed by a distribution, not an anecdote. Results are cached to disk
# (same pattern as the aesthetic feature cache) so the app does not
# recompute this on every load.
# =========================

BATCH_OVERLAP_CACHE_PATH = FEATURE_DIR / "batch_overlap_stats.csv"


def compute_batch_overlap_stats(sample_indices, top_k=5, include_aesthetic=True):
    """
    For each query index in sample_indices, compute the top_k recommendations
    under every available method, then record the pairwise overlap between
    methods. Returns a long-format DataFrame: one row per (query, method pair).
    """
    method_matrices = {
        "Colour features": features_dict["Colour features"],
        "Pixel-level features": features_dict["Pixel-level features"],
        "CNN embeddings": features_dict["CNN embeddings"],
    }
    if include_aesthetic and aesthetic_cache_ready:
        method_matrices["Aesthetic Affinity Lens"] = features_dict["Aesthetic Affinity Lens"]

    rows = []
    progress = st.progress(0, text="Running batch overlap analysis...")
    total = len(sample_indices)

    for step, query_index in enumerate(sample_indices):
        query_index = int(query_index)
        results_this_query = {}
        for method_name, matrix in method_matrices.items():
            indices, scores = get_top_k(matrix, query_index, top_k)
            results_this_query[method_name] = set(int(i) for i in indices)

        method_names = list(results_this_query.keys())
        for a, b in itertools.combinations(method_names, 2):
            set_a = results_this_query[a]
            set_b = results_this_query[b]
            shared = len(set_a.intersection(set_b))
            ratio = shared / top_k if top_k > 0 else 0
            rows.append({
                "query_index": query_index,
                "method_pair": f"{a} vs {b}",
                "shared_recommendations": shared,
                "overlap_ratio": ratio,
            })
        progress.progress((step + 1) / total, text=f"Running batch overlap analysis {step + 1}/{total}")

    progress.empty()
    result_df = pd.DataFrame(rows)
    BATCH_OVERLAP_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(BATCH_OVERLAP_CACHE_PATH, index=False)
    return result_df


@st.cache_data(show_spinner=False)
def load_batch_overlap_cache():
    """Load a previously computed batch overlap analysis, if one exists."""
    if not BATCH_OVERLAP_CACHE_PATH.exists():
        return None
    try:
        return pd.read_csv(BATCH_OVERLAP_CACHE_PATH)
    except Exception:
        return None


def summarise_batch_overlap(long_df):
    """Aggregate the long-format overlap table into per-pair mean/std/n."""
    summary = (
        long_df.groupby("method_pair")["overlap_ratio"]
        .agg(mean_overlap="mean", std_overlap="std", n_queries="count")
        .reset_index()
        .sort_values("mean_overlap", ascending=False)
    )
    summary["mean_overlap"] = summary["mean_overlap"].round(3)
    summary["std_overlap"] = summary["std_overlap"].fillna(0.0).round(3)
    return summary


def render_batch_overlap_chart(long_df):
    """
    Render a dark-themed box plot of overlap ratio per method pair across
    the full sample of queries — the aggregate counterpart to the
    single-query overlap table on Compare Results.
    """
    pairs = list(long_df["method_pair"].unique())
    data = [long_df.loc[long_df["method_pair"] == pair, "overlap_ratio"].values for pair in pairs]

    fig, ax = plt.subplots(figsize=(7.4, 4.0), dpi=150)
    _style_mpl_axes(ax, fig)

    box = ax.boxplot(
        data,
        labels=[p.replace(" vs ", "\nvs\n") for p in pairs],
        patch_artist=True,
        widths=0.55,
        medianprops=dict(color=MPL_GOLD_SOFT, linewidth=1.6),
        whiskerprops=dict(color=MPL_TEXT, linewidth=1.0),
        capprops=dict(color=MPL_TEXT, linewidth=1.0),
        flierprops=dict(markeredgecolor=MPL_TEXT, markersize=3, alpha=0.5),
    )
    for patch in box["boxes"]:
        patch.set_facecolor(MPL_GOLD)
        patch.set_alpha(0.28)
        patch.set_edgecolor(MPL_GOLD_SOFT)

    ax.set_ylabel("Overlap ratio (shared / top-k)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"Method agreement across {long_df['query_index'].nunique()} query images")
    ax.tick_params(axis="x", labelsize=7.5)

    buffer = BytesIO()
    fig.tight_layout()
    fig.savefig(buffer, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


# =========================
# Display helpers
# =========================

def save_match_to_board(index, method_name, score):
    """
    Save a recommended artwork into the reflection board.
    The same artwork can be saved once per algorithmic lens.
    """
    row = df.iloc[index]

    saved_item = {
        "index": int(index),
        "title": str(row.get("title", "Untitled")),
        "date": str(row.get("date", "Unknown date")),
        "method": str(method_name),
        "score": float(score) if score is not None else None,
        "local_path": str(row.get("local_path", "")),
    }

    already_saved = any(
        item["index"] == saved_item["index"] and item["method"] == saved_item["method"]
        for item in st.session_state.saved_matches
    )

    if not already_saved:
        st.session_state.saved_matches.append(saved_item)



@st.cache_data(show_spinner=False)
def make_display_thumbnail(image_path, max_width=720):
    """Return a resized PIL image for faster repeated display in Streamlit."""
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    if width > max_width:
        new_height = int(height * (max_width / width))
        image = image.resize((max_width, new_height))
    return image


@st.cache_data(show_spinner=False)
def image_path_to_data_uri(image_path, max_width=720):
    """Create a resized base64 image so artwork previews are not clickable/fullscreen."""
    image = make_display_thumbnail(str(image_path), max_width=max_width)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def pil_image_to_data_uri(image, max_width=720):
    """Create a resized base64 image from a PIL image for non-clickable display."""
    image = image.convert("RGB")
    width, height = image.size
    if width > max_width:
        new_height = int(height * (max_width / width))
        image = image.resize((max_width, new_height))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def safe_image_uri_from_index(index, width=520):
    """Safely return a resized data URI for the homepage archive grid."""
    try:
        idx = int(index)
        if idx < 0 or idx >= len(df):
            return ""
        image_path = df.iloc[idx].get("local_path", "")
        if pd.isna(image_path) or str(image_path).strip() == "":
            return ""
        return image_path_to_data_uri(str(image_path), max_width=width)
    except Exception:
        return ""


def display_image_fast(image_path, caption=None, use_container_width=True, max_width=720):
    """Display a non-clickable artwork image. This avoids the Streamlit image modal with no obvious return button."""
    try:
        data_uri = image_path_to_data_uri(str(image_path), max_width=max_width)
        caption_html = f'<div class="nonclick-caption">{caption}</div>' if caption else ''
        st.markdown(
            f'<figure class="nonclick-figure"><img class="nonclick-img" src="{data_uri}">{caption_html}</figure>',
            unsafe_allow_html=True,
        )
    except Exception:
        st.image(str(image_path), caption=caption, use_container_width=use_container_width)


def display_pil_image_nonclickable(image, caption=None, max_width=720):
    try:
        data_uri = pil_image_to_data_uri(image, max_width=max_width)
        caption_html = f'<div class="nonclick-caption">{caption}</div>' if caption else ''
        st.markdown(
            f'<figure class="nonclick-figure"><img class="nonclick-img" src="{data_uri}">{caption_html}</figure>',
            unsafe_allow_html=True,
        )
    except Exception:
        st.image(image, caption=caption, use_container_width=True)


METHOD_CHIP_CLASS = {
    "Colour features": "colour",
    "Pixel-level features": "pixel",
    "CNN embeddings": "cnn",
    "Aesthetic Affinity Lens": "lens",
}


def method_chip_html(method_name):
    cls = METHOD_CHIP_CLASS.get(method_name, "lens")
    return f'<span class="method-chip {cls}"><span class="dot"></span>{html.escape(method_name)}</span>'


def show_artwork_card(df, index, score=None, method_name=None):
    row = df.iloc[index]
    image_path = row["local_path"]

    title = str(row.get("title", "Untitled"))
    date = str(row.get("date", "Unknown date"))

    # Artwork image
    display_image_fast(image_path, use_container_width=True, max_width=560)

    # Artwork title
    st.markdown(f'<div class="result-card-title">{html.escape(title)}</div>', unsafe_allow_html=True)

    # Date
    st.markdown(f'<div class="result-card-date">{html.escape(date)}</div>', unsafe_allow_html=True)

    # Similarity score
    if score is not None:
        st.markdown(f'<div class="result-card-score">Similarity · {score:.3f}</div>', unsafe_allow_html=True)

    # Save button for reflection board
    if method_name is not None and score is not None:
        if st.button(
            "＋ Collect for report",
            key=f"save_{method_name}_{index}_{score:.4f}",
            use_container_width=True,
        ):
            save_match_to_board(index, method_name, score)
            st.toast("Collected for your final report", icon="✅")

def section_title(title, step=None, total=None, eyebrow=None):
    kicker_html = ""
    if step is not None and total is not None:
        kicker_html = f'<div class="kicker"><span class="num">{step}</span><span>{html.escape(eyebrow or "Stage")}</span></div>'
    elif eyebrow:
        kicker_html = f'<div class="kicker">{html.escape(eyebrow)}</div>'
    st.markdown(
        f"""
        <div class="section-head">
            {kicker_html}
            <h2>{title}</h2>
            <div class="rule"></div>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_method_interpretation(method_name):
    if method_name == "Colour features":
        st.markdown(method_chip_html(method_name), unsafe_allow_html=True)
        st.caption(
            "Interpretation: this method privileges colour palette, brightness and tonal distribution. "
            "It may connect artworks that look visually similar in colour even when their subject matter differs."
        )

    elif method_name == "Pixel-level features":
        st.markdown(method_chip_html(method_name), unsafe_allow_html=True)
        st.caption(
            "Interpretation: this method privileges low-level layout, composition and large visual blocks. "
            "It may be sensitive to image framing, aspect ratio and tonal structure rather than semantic content."
        )

    elif method_name == "CNN embeddings":
        st.markdown(method_chip_html(method_name), unsafe_allow_html=True)
        st.caption(
            "Interpretation: this method uses a pre-trained ResNet18 model to capture higher-level visual patterns. "
            "It may group artworks by subject matter, objects, figures, scenes or learned visual semantics."
        )

    elif method_name == "Aesthetic Affinity Lens":
        st.markdown(method_chip_html(method_name), unsafe_allow_html=True)
        st.caption(
            "Interpretation: this experimental lens combines atmosphere, texture/brushwork proxies, visual rhythm and CNN-based affinity. "
            "It is designed to explore ambiguous aesthetic relationships rather than fixed labels of style, genre or period."
        )


def show_recommendations(df, features, query_index, top_k, method_name):
    indices, scores = get_top_k(features, query_index, top_k)

    st.subheader(method_name)
    show_method_interpretation(method_name)

    cols = st.columns(top_k)

    for col, idx, score in zip(cols, indices, scores):
        with col:
            show_artwork_card(df, idx, score, method_name)


def app_footer():
    st.markdown(
        f"""
        <div class="app-footer">
            <div class="brand">
                <div class="mark">AS</div>
                <b>Aesthetic Similarity Explorer</b>
            </div>
            <div class="meta">Rijksmuseum · Dutch Paintings of the Seventeenth Century · Computational aesthetics research prototype · {datetime.now().year}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def empty_state(glyph, title, sub):
    st.markdown(
        f"""
        <div class="empty-state">
            <div class="glyph">{glyph}</div>
            <div class="title">{html.escape(title)}</div>
            <div class="sub">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )



# =========================
# Main app
# =========================

df = load_metadata()
features_dict = load_features()

# Load precomputed interpretable aesthetic proxy features.
# The app does NOT compute these automatically on startup, so GitHub/deployed demos open quickly.
aesthetic_feature_df = load_aesthetic_feature_table(tuple(df["local_path"].astype(str)))
aesthetic_cache_ready = aesthetic_feature_df is not None

if aesthetic_cache_ready:
    aesthetic_matrix_raw = aesthetic_feature_df[AESTHETIC_FEATURE_COLUMNS].to_numpy(dtype="float32")
    aesthetic_matrix_norm, aesthetic_mean, aesthetic_std = standardize_feature_matrix(aesthetic_matrix_raw)
else:
    aesthetic_feature_df = pd.DataFrame(
        np.zeros((len(df), len(AESTHETIC_FEATURE_COLUMNS)), dtype="float32"),
        columns=AESTHETIC_FEATURE_COLUMNS,
    )
    aesthetic_matrix_raw = aesthetic_feature_df[AESTHETIC_FEATURE_COLUMNS].to_numpy(dtype="float32")
    aesthetic_matrix_norm, aesthetic_mean, aesthetic_std = standardize_feature_matrix(aesthetic_matrix_raw)

features_dict["Aesthetic Affinity Lens"] = aesthetic_matrix_norm


# =========================
# Report generation
# =========================

def get_current_query_summary(df):
    if st.session_state.query_mode == "Select artwork from museum dataset":
        idx = int(st.session_state.query_index)
        row = df.iloc[idx]
        return {
            "Query type": "Museum dataset artwork",
            "Query index": str(idx),
            "Query title": str(row.get("title", "Untitled")),
            "Date": str(row.get("date", "Unknown")),
            "Object ID": str(row.get("object_id", "Unknown")),
        }
    return {
        "Query type": "Uploaded external image",
        "Query index": "N/A",
        "Query title": "Uploaded image",
        "Date": "N/A",
        "Object ID": "N/A",
    }


def build_final_report_markdown(df):
    query_summary = get_current_query_summary(df)
    weights = {
        "Atmosphere": st.session_state.get("w_atmosphere", 0.25),
        "Texture / brushwork": st.session_state.get("w_texture", 0.25),
        "Visual rhythm": st.session_state.get("w_rhythm", 0.20),
        "CNN visual affinity": st.session_state.get("w_cnn", 0.30),
    }

    lines = []
    lines.append("# Aesthetic Similarity Explorer — Final Similarity Trace")
    lines.append("")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")
    lines.append("## Research Question")
    lines.append("How does machine vision mediate the exploration of aesthetic similarity in digital art collections?")
    lines.append("")
    lines.append("## Query Image")
    for key, value in query_summary.items():
        lines.append(f"- **{key}:** {value}")
    lines.append("")
    lines.append("## Current System Settings")
    lines.append(f"- **Number of recommendations:** {st.session_state.get('global_top_k', 'N/A')}")
    lines.append(f"- **Similarity method:** {st.session_state.get('global_method_choice', 'N/A')}")
    lines.append("")
    lines.append("## Custom Aesthetic Lens Weights")
    for key, value in weights.items():
        try:
            lines.append(f"- **{key}:** {float(value):.2f}")
        except Exception:
            lines.append(f"- **{key}:** {value}")
    lines.append("")
    lines.append("## Collected Matches")
    saved = st.session_state.get("saved_matches", [])
    if not saved:
        lines.append("No matches were collected for this report.")
    else:
        for i, item in enumerate(saved, start=1):
            lines.append(f"### {i}. {item.get('title', 'Untitled')}")
            lines.append(f"- **Date:** {item.get('date', 'Unknown date')}")
            lines.append(f"- **Algorithmic lens:** {item.get('method', 'Unknown')}")
            score = item.get("score")
            if score is not None:
                lines.append(f"- **Similarity score:** {float(score):.3f}")
            lines.append("")
    lines.append("## Reflection Notes")
    lines.append(st.session_state.get("reflection_notes", "") or "No reflection notes added.")
    lines.append("")
    lines.append("## Most Meaningful Algorithmic Lens")
    lines.append(st.session_state.get("selected_method_notes", "") or "No note added.")
    lines.append("")
    lines.append("## Final Insight")
    lines.append(st.session_state.get("final_insight", "") or "No final insight added.")
    lines.append("")
    lines.append("## Dissertation Argument")
    lines.append(
        "This prototype does not claim to identify one objective form of aesthetic similarity. "
        "Instead, it records how different computational lenses mediate the translation of an image into "
        "comparable features, and how human reflection responds to that mediation, together producing "
        "a trace of aesthetic interpretation beyond fixed labels."
    )
    lines.append("")
    return "\n".join(lines)


def build_final_report_html(report_markdown):
    safe = report_markdown.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    safe = safe.replace("\n", "<br>")
    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Aesthetic Similarity Explorer Report</title>
<style>
body {{ background:#090704; color:#EDE0CB; font-family: Arial, sans-serif; line-height:1.6; padding:48px; }}
.report {{ max-width:900px; margin:auto; background:rgba(20,14,8,.92); border:1px solid #9D6C26; border-radius:18px; padding:36px; }}
h1,h2,h3 {{ color:#E7C474; font-family: Georgia, serif; }}
</style>
</head>
<body><div class="report">{safe}</div></body></html>"""

# =========================
# Session state
# =========================

if "saved_matches" not in st.session_state:
    st.session_state.saved_matches = []

if "reflection_notes" not in st.session_state:
    st.session_state.reflection_notes = ""

if "selected_method_notes" not in st.session_state:
    st.session_state.selected_method_notes = ""

if "final_insight" not in st.session_state:
    st.session_state.final_insight = ""



# =========================
# Click-through journey interface (single-file, no Streamlit multipage sidebar)
# =========================

JOURNEY_PAGES = [
    "Opening",
    "Query Image",
    "Aesthetic Experiments",
    "Compare Results",
    "Reflection Board",
    "Final Trace",
    "Feature Space & Dataset",
]

JOURNEY_ICONS = {
    "Opening": "◆",
    "Query Image": "◎",
    "Aesthetic Experiments": "✦",
    "Compare Results": "⇄",
    "Reflection Board": "▤",
    "Final Trace": "▣",
    "Feature Space & Dataset": "◈",
}

if "journey_page" not in st.session_state:
    st.session_state.journey_page = "Opening"

if "query_mode" not in st.session_state:
    st.session_state.query_mode = "Select artwork from museum dataset"

if "query_index" not in st.session_state:
    st.session_state.query_index = 0

if "artwork_selector_index" not in st.session_state:
    st.session_state.artwork_selector_index = int(st.session_state.query_index)

if "artwork_index_slider" not in st.session_state:
    st.session_state.artwork_index_slider = int(st.session_state.query_index)

if "uploaded_image_bytes" not in st.session_state:
    st.session_state.uploaded_image_bytes = None

if "uploaded_query_features" not in st.session_state:
    st.session_state.uploaded_query_features = None

if "query_aesthetic_raw" not in st.session_state:
    st.session_state.query_aesthetic_raw = None

if "query_aesthetic_dict" not in st.session_state:
    st.session_state.query_aesthetic_dict = None

if "query_cnn_vector" not in st.session_state:
    st.session_state.query_cnn_vector = None


def select_query_index(idx):
    """Single source of truth for artwork selection.
    Search cards, full dropdown and index slider all call this function, so they stay synchronised.
    """
    idx = int(idx)
    idx = max(0, min(idx, len(df) - 1))
    st.session_state.query_index = idx
    st.session_state.artwork_selector_index = idx
    st.session_state.artwork_index_slider = idx


def sync_query_from_dropdown():
    select_query_index(st.session_state.artwork_selector_index)


def sync_query_from_slider():
    select_query_index(st.session_state.artwork_index_slider)


def scroll_to_top_once():
    """Reset scroll once on page change without repeatedly dragging the user back upward."""
    components.html(
        """
        <script>
        const w = window.parent;
        const d = w.document;
        function scrollTopOnce() {
            try { w.scrollTo({top: 0, left: 0, behavior: 'auto'}); } catch(e) { try { w.scrollTo(0,0); } catch(_) {} }
            const selectors = [
                'html', 'body',
                '[data-testid="stAppViewContainer"]',
                '[data-testid="stMain"]',
                '[data-testid="stMainBlockContainer"]',
                'section.main', 'main', '.main', '.block-container'
            ];
            selectors.forEach(sel => {
                d.querySelectorAll(sel).forEach(el => {
                    try { el.scrollTop = 0; } catch(e) {}
                    try { el.scrollLeft = 0; } catch(e) {}
                });
            });
        }
        scrollTopOnce();
        setTimeout(scrollTopOnce, 60);
        </script>
        """,
        height=0,
        width=0,
    )

def go_to_page(page_name, rerun=False):
    st.session_state.journey_page = page_name
    st.session_state._scroll_to_top = True
    if rerun:
        st.rerun()


def current_page_index():
    return JOURNEY_PAGES.index(st.session_state.journey_page)


def show_journey_navigation():
    current = st.session_state.journey_page
    idx = current_page_index()
    total = len(JOURNEY_PAGES)
    progress_pct = int(((idx + 1) / total) * 100)

    st.markdown('<div class="stepper-wrap">', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="stepper-meta">
            <span class="stage">{JOURNEY_ICONS.get(current, "")} &nbsp;{current}</span>
            <span class="count">STAGE {idx + 1} OF {total}</span>
        </div>
        <div class="stepper-track"><div class="stepper-fill" style="width:{progress_pct}%;"></div></div>
        """,
        unsafe_allow_html=True,
    )

    row1 = st.columns(4)
    row2 = st.columns(3)
    nav_rows = [row1, row2]

    for i, page_name in enumerate(JOURNEY_PAGES):
        row = nav_rows[0] if i < 4 else nav_rows[1]
        col = row[i] if i < 4 else row[i - 4]
        label = f"{JOURNEY_ICONS.get(page_name, '')}  {i+1}. {page_name}"
        button_type = "primary" if page_name == current else "secondary"
        with col:
            st.button(
                label,
                key=f"top_nav_{page_name}",
                type=button_type,
                use_container_width=True,
                on_click=go_to_page,
                args=(page_name,),
            )
    st.markdown('</div>', unsafe_allow_html=True)


def show_next_previous_buttons():
    idx = current_page_index()
    st.markdown("<hr>", unsafe_allow_html=True)
    left, mid, right = st.columns([1, 2, 1])
    with left:
        if idx > 0:
            st.button(
                "← Previous",
                use_container_width=True,
                key=f"prev_{st.session_state.journey_page}",
                on_click=go_to_page,
                args=(JOURNEY_PAGES[idx - 1],),
            )
    with mid:
        st.markdown(
            f'<div style="text-align:center; padding-top:0.5rem; color:var(--text-faint); font-size:0.78rem; letter-spacing:0.04em;">'
            f'{idx + 1} / {len(JOURNEY_PAGES)}</div>',
            unsafe_allow_html=True,
        )
    with right:
        if idx < len(JOURNEY_PAGES) - 1:
            st.button(
                "Next →",
                use_container_width=True,
                key=f"next_{st.session_state.journey_page}",
                on_click=go_to_page,
                args=(JOURNEY_PAGES[idx + 1],),
            )


def shorten_title(title, max_length=70):
    title = str(title)
    if len(title) > max_length:
        return title[:max_length] + "..."
    return title


def get_active_query_objects():
    """Return current query image, aesthetic vector/dict and CNN vector for all pages."""
    if st.session_state.query_mode == "Select artwork from museum dataset":
        query_index = int(st.session_state.query_index)
        query_row = df.iloc[query_index]
        query_image = Image.open(query_row["local_path"]).convert("RGB")
        query_aesthetic_raw = aesthetic_matrix_raw[query_index]
        query_aesthetic_dict = aesthetic_feature_df.iloc[query_index].to_dict()
        query_cnn_vector = features_dict["CNN embeddings"][query_index]
        uploaded_features = None
        return query_image, query_index, query_aesthetic_raw, query_aesthetic_dict, query_cnn_vector, uploaded_features

    if st.session_state.uploaded_image_bytes is None:
        return None, None, None, None, None, None

    from io import BytesIO
    query_image = Image.open(BytesIO(st.session_state.uploaded_image_bytes)).convert("RGB")
    query_aesthetic_dict = extract_aesthetic_feature_dict_from_image(query_image)
    query_aesthetic_raw = np.array([query_aesthetic_dict[col] for col in AESTHETIC_FEATURE_COLUMNS], dtype="float32")
    query_cnn_vector = extract_cnn_feature_from_image(query_image).reshape(-1)
    uploaded_features = {
        "Colour features": extract_colour_feature_from_image(query_image),
        "Pixel-level features": extract_pixel_feature_from_image(query_image),
        "CNN embeddings": query_cnn_vector.reshape(1, -1),
        "Aesthetic Affinity Lens": standardize_query_vector(query_aesthetic_raw, aesthetic_mean, aesthetic_std).reshape(1, -1),
    }
    return query_image, None, query_aesthetic_raw, query_aesthetic_dict, query_cnn_vector, uploaded_features


def get_results_for_active_query(method_name, feature_matrix, top_k):
    query_image, query_index, query_aesthetic_raw, query_aesthetic_dict, query_cnn_vector, uploaded_features = get_active_query_objects()

    if query_image is None:
        return None, None

    if method_name == "Aesthetic Affinity Lens":
        exclude_index = query_index if st.session_state.query_mode == "Select artwork from museum dataset" else None
        return get_top_k_custom_aesthetic_lens(
            query_aesthetic_raw,
            aesthetic_matrix_raw,
            query_cnn_vector,
            features_dict["CNN embeddings"],
            top_k=top_k,
            exclude_index=exclude_index,
            atmosphere_weight=atmosphere_weight,
            texture_weight=texture_weight,
            rhythm_weight=rhythm_weight,
            cnn_weight=cnn_weight,
        )

    if st.session_state.query_mode == "Select artwork from museum dataset":
        return get_top_k(feature_matrix, query_index, top_k)

    query_feature = uploaded_features[method_name]
    return get_top_k_from_external_query(query_feature, feature_matrix, top_k)


# =========================
# Persistent left sidebar settings only
# =========================

st.sidebar.markdown(
    """
    <div class="sb-brand">
        <div class="sb-brand-mark">AS</div>
        <div class="sb-brand-text">
            <b>Aesthetic Similarity</b>
            <span>Explorer · v1.0</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown('<div class="sb-label">Retrieval settings</div>', unsafe_allow_html=True)

top_k = st.sidebar.slider(
    "Number of recommendations",
    min_value=3,
    max_value=20,
    value=5,
    key="global_top_k"
)

method_choice = st.sidebar.radio(
    "Similarity method",
    [
        "Compare all methods",
        "Colour features",
        "Pixel-level features",
        "CNN embeddings",
        "Aesthetic Affinity Lens",
    ],
    key="global_method_choice",
    label_visibility="visible"
)

st.sidebar.markdown('<div class="sb-label">Custom aesthetic lens</div>', unsafe_allow_html=True)
st.sidebar.caption("Tune the combined lens — the creative-control layer of the prototype.")
atmosphere_weight = st.sidebar.slider("Atmosphere", 0.0, 1.0, 0.25, 0.05, key="w_atmosphere")
texture_weight = st.sidebar.slider("Texture / brushwork", 0.0, 1.0, 0.25, 0.05, key="w_texture")
rhythm_weight = st.sidebar.slider("Visual rhythm", 0.0, 1.0, 0.20, 0.05, key="w_rhythm")
cnn_weight = st.sidebar.slider("CNN visual affinity", 0.0, 1.0, 0.30, 0.05, key="w_cnn")

if aesthetic_cache_ready:
    st.sidebar.markdown('<div class="sidebar-status"><span class="dot"></span>Aesthetic feature cache loaded</div>', unsafe_allow_html=True)
else:
    st.sidebar.markdown('<div class="sidebar-status warn"><span class="dot"></span>Aesthetic cache missing</div>', unsafe_allow_html=True)
    if st.sidebar.button("Build feature cache", use_container_width=True):
        aesthetic_feature_df = build_aesthetic_feature_cache(tuple(df["local_path"].astype(str)))
        st.cache_data.clear()
        st.rerun()

st.sidebar.markdown('<div class="sb-label">Method guide</div>', unsafe_allow_html=True)
with st.sidebar.expander("Colour features", expanded=False):
    st.caption("A proxy for atmospheric similarity: palette, light, warmth and tonal mood.")
with st.sidebar.expander("Pixel-level features", expanded=False):
    st.caption("A proxy for compositional similarity: layout, density and spatial rhythm.")
with st.sidebar.expander("CNN embeddings", expanded=False):
    st.caption("A proxy for learned visual affinity: subject matter, texture, scenes and higher-level patterns.")
with st.sidebar.expander("Aesthetic Affinity Lens", expanded=False):
    st.caption("Combines atmosphere, texture, rhythm and CNN features according to the sliders above.")

# =========================
# Main click-through navigation
# =========================

page = st.session_state.journey_page
if st.session_state.get("_last_rendered_journey_page") != page or st.session_state.get("_scroll_to_top", False):
    scroll_to_top_once()
st.session_state._last_rendered_journey_page = page
show_journey_navigation()


# =========================
# Page: Opening
# =========================
if page == "Opening":
    # Stable visual landing page: large title + archive image wall.
    hero_indices = [0, 4, 12, 19, 41, 59, 71, 95]
    tile_classes = ["big", "tall", "small", "small", "small", "small", "wide", "small"]
    tiles = []
    for idx, tile_class in zip(hero_indices, tile_classes):
        uri = safe_image_uri_from_index(idx, width=520)
        if uri:
            title = html.escape(shorten_title(df.iloc[idx].get("title", "Untitled"), 56))
            tiles.append(f'<a class="landing-image-tile {tile_class}" href="?detail_idx={idx}#archive-detail" title="View artwork details"><img src="{uri}" alt="{title}"><div class="tile-caption">{idx} · {title}</div></a>')

    tiles_html = "".join(tiles)
    hero_html = f"""
    <div class="landing-hero">
        <section class="landing-copy">
            <div class="landing-kicker"><span class="dash"></span>Machine Learning · Museum Archive · Aesthetic Exploration</div>
            <div class="landing-title">Aesthetic<br><em>Similarity</em><br>Explorer</div>
            <p class="landing-subtitle">
                A visual research workspace for exploring how machine learning constructs relationships between artworks
                beyond fixed labels of style, genre and period.
            </p>
            <div class="landing-tag-row">
                <span class="landing-tag">atmosphere</span>
                <span class="landing-tag">texture</span>
                <span class="landing-tag">brushwork proxy</span>
                <span class="landing-tag">visual rhythm</span>
                <span class="landing-tag">visual temperament</span>
                <span class="landing-tag">artistic affinity</span>
            </div>
        </section>
        <section class="landing-gallery">
            <div class="landing-image-grid">{tiles_html}</div>
            <div class="landing-metrics">
                <div class="landing-metric"><b>{len(df)}</b><span>museum artworks</span></div>
                <div class="landing-metric"><b>5</b><span>aesthetic experiments</span></div>
                <div class="landing-metric"><b>1</b><span>exportable trace</span></div>
            </div>
        </section>
    </div>
    """
    st.markdown(hero_html, unsafe_allow_html=True)

    # Clickable archive detail panel. Homepage tiles update the URL with detail_idx.
    try:
        raw_detail_idx = st.query_params.get("detail_idx", None)
        if isinstance(raw_detail_idx, list):
            raw_detail_idx = raw_detail_idx[0] if raw_detail_idx else None
        detail_idx = int(raw_detail_idx) if raw_detail_idx is not None else None
    except Exception:
        detail_idx = None

    if detail_idx is not None and 0 <= detail_idx < len(df):
        detail_row = df.iloc[detail_idx]
        detail_title = html.escape(str(detail_row.get("title", "Untitled")))
        detail_date = html.escape(str(detail_row.get("date", "Unknown date")))
        detail_object_id = html.escape(str(detail_row.get("object_id", "Unknown")))
        detail_uri = safe_image_uri_from_index(detail_idx, width=900)
        st.markdown('<div id="archive-detail" class="archive-detail-panel">', unsafe_allow_html=True)
        c_img, c_txt = st.columns([1.05, 1.0], gap="large")
        with c_img:
            if detail_uri:
                st.markdown(f'<img class="nonclick-img" src="{detail_uri}" alt="{detail_title}">', unsafe_allow_html=True)
        with c_txt:
            st.markdown(f'<div class="archive-detail-title">{detail_idx} · {detail_title}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="archive-detail-meta"><b>Date:</b> {detail_date}<br><b>Object ID:</b> {detail_object_id}</div>', unsafe_allow_html=True)
            try:
                profile = aesthetic_feature_df.iloc[detail_idx].to_dict()
                st.markdown('<div class="detail-chip-row">' + ''.join([f'<span class="detail-chip">{html.escape(str(k))}: {float(v):.3f}</span>' for k, v in list(profile.items())[:5]]) + '</div>', unsafe_allow_html=True)
            except Exception:
                pass
            st.markdown('<div class="archive-detail-note">This enlarged view is for inspecting surface, composition, colour atmosphere and possible visual affinity before choosing a query image.</div>', unsafe_allow_html=True)
            if st.button("Use this artwork as query", key=f"home_use_query_{detail_idx}"):
                select_query_index(detail_idx)
                st.session_state.journey_page = "Query Image"
                st.query_params.clear()
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="site-section-card">
        <h3>Research question</h3>
        <p>How does machine vision mediate the exploration of aesthetic similarity in digital art collections?</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="mini-grid">
        <div class="mini-card">
            <span class="mini-step">01</span>
            <h4>Choose a visual entry point</h4>
            <p>Select a museum artwork or upload an external image to begin the exploration.</p>
        </div>
        <div class="mini-card">
            <span class="mini-step">02</span>
            <h4>Compare algorithmic lenses</h4>
            <p>Inspect how colour, pixels, CNN embeddings and custom aesthetic weighting each mediate a different pathway.</p>
        </div>
        <div class="mini-card">
            <span class="mini-step">03</span>
            <h4>Generate a final trace</h4>
            <p>Collect meaningful matches, add reflection notes, and export an exploration report.</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Start exploration →", type="primary", use_container_width=True):
        go_to_page("Query Image", rerun=True)

    app_footer()

# =========================
# Page: Query Image
# =========================
elif page == "Query Image":
    section_title("Choose a query image", step=2, total=len(JOURNEY_PAGES), eyebrow="Query")

    st.markdown("""
    <div class="custom-card">
        <p>
            Start from inside the museum collection, or bring in an outside image. The question is not only
            “which image is similar?”, but how the system translates the query into museum relationships
            through atmosphere, texture, composition and learned visual affinity.
        </p>
    </div>
    """, unsafe_allow_html=True)

    query_mode = st.radio(
        "Choose query mode",
        ["Select artwork from museum dataset", "Upload your own image"],
        index=0 if st.session_state.query_mode == "Select artwork from museum dataset" else 1,
        horizontal=True,
        key="query_mode_radio"
    )
    st.session_state.query_mode = query_mode

    if query_mode == "Select artwork from museum dataset":
        st.markdown("### Choose an artwork from the dataset")
        st.caption("Search by keyword, click a result card, or use the full title dropdown / index slider.")

        artwork_indices = list(range(len(df)))
        artwork_labels = [
            f"{i}: {shorten_title(row['title'], 90)}"
            for i, row in df.iterrows()
        ]

        # Keep all three selection controls synchronised before rendering.
        current_idx = max(0, min(int(st.session_state.query_index), len(df) - 1))
        st.session_state.query_index = current_idx
        st.session_state.artwork_selector_index = current_idx
        st.session_state.artwork_index_slider = current_idx

        search_term = st.text_input(
            "Optional title search",
            value=st.session_state.get("dataset_title_search", ""),
            placeholder="Type a word from an artwork title, for example portrait, winter, landscape...",
            key="dataset_title_search"
        )

        if search_term.strip():
            matches = df[df["title"].astype(str).str.contains(search_term.strip(), case=False, na=False)].head(9)
            if len(matches) > 0:
                st.caption("Search results — click a card to select it")
                match_cols = st.columns(3)
                for pos, (match_index, match_row) in enumerate(matches.iterrows()):
                    with match_cols[pos % 3]:
                        button_label = f"{match_index}: {shorten_title(match_row['title'], 44)}"
                        if st.button(
                            button_label,
                            key=f"search_pick_{match_index}_{search_term}",
                            use_container_width=True,
                        ):
                            select_query_index(int(match_index))
                            st.rerun()
            else:
                st.info("No title match found. Try another keyword, or use the full dropdown below.")

        st.markdown("#### Full artwork title dropdown")
        st.selectbox(
            "Choose from all artwork titles",
            options=artwork_indices,
            format_func=lambda i: artwork_labels[int(i)],
            key="artwork_selector_index",
            on_change=sync_query_from_dropdown,
        )

        st.slider(
            "Artwork index",
            min_value=0,
            max_value=len(df) - 1,
            key="artwork_index_slider",
            on_change=sync_query_from_slider,
        )

        query_row = df.iloc[int(st.session_state.query_index)]
        selected_title = str(query_row.get("title", "Untitled"))

        st.markdown(
            f'<div class="glass-field"><strong>Selected artwork</strong><br>{st.session_state.query_index}: {selected_title}</div>',
            unsafe_allow_html=True
        )

        left_col, right_col = st.columns([1, 2])
        with left_col:
            display_image_fast(query_row["local_path"], caption="Museum dataset query", use_container_width=True, max_width=720)
        with right_col:
            st.markdown(f"### {query_row['title']}")
            st.write(f"**Date:** {query_row.get('date', 'Unknown')}")
            st.write(f"**Object ID:** {query_row.get('object_id', 'Unknown')}")
            st.info("This selected artwork will be used by the next pages until you choose a different query.")

    else:
        uploaded_file = st.file_uploader(
            "Upload an image as an external visual query",
            type=["jpg", "jpeg", "png"],
            key="upload_query_file"
        )
        if uploaded_file is not None:
            st.session_state.uploaded_image_bytes = uploaded_file.getvalue()

        if st.session_state.uploaded_image_bytes is None:
            empty_state("↑", "No image uploaded yet", "Upload a JPG or PNG to begin external image matching against the museum collection.")
        else:
            from io import BytesIO
            uploaded_image = Image.open(BytesIO(st.session_state.uploaded_image_bytes)).convert("RGB")
            left_col, right_col = st.columns([1, 2])
            with left_col:
                display_pil_image_nonclickable(uploaded_image, caption="Uploaded query image", max_width=720)
            with right_col:
                st.markdown("### Uploaded external image")
                st.write("This image is translated into the Rijksmuseum collection through different computational feature representations.")
                st.info("The uploaded image has been saved for the next pages in this session.")

    show_next_previous_buttons()
    app_footer()


# =========================
# Page: Aesthetic Experiments
# =========================
elif page == "Aesthetic Experiments":
    section_title("Aesthetic feature experiments", step=3, total=len(JOURNEY_PAGES), eyebrow="Experiments")
    query_image, query_index, query_aesthetic_raw, query_aesthetic_dict, query_cnn_vector, uploaded_features = get_active_query_objects()

    if query_image is None:
        empty_state("◎", "No query image selected", "Go back to Query Image to select an artwork or upload one before running experiments.")
        if st.button("Go to Query Image →", type="primary"):
            go_to_page("Query Image", rerun=True)
    else:
        show_mediation_panel(query_image)

        if not aesthetic_cache_ready:
            st.markdown("""
            <div class="highlight-box">
                <strong>Aesthetic feature cache is not loaded.</strong><br>
                The app is intentionally not computing these features on startup, so the demo opens quickly for assessors.
                Use the sidebar button <strong>Build feature cache</strong>, or include <code>features/aesthetic_proxy_features.csv</code> in the GitHub repository.
            </div>
            """, unsafe_allow_html=True)
            show_next_previous_buttons()
            app_footer()
            st.stop()

        st.markdown("""
        <div class="custom-card">
            <h3>What is being tested?</h3>
            <p>
                These experiments treat atmosphere, brushwork, texture, visual rhythm and visual temperament as
                computational proxies. They do not claim to objectively measure artistic personality; instead,
                they make visible how different kinds of visual evidence can support different interpretations of similarity.
            </p>
        </div>
        """, unsafe_allow_html=True)

        qcol1, qcol2 = st.columns([1, 2])
        with qcol1:
            display_pil_image_nonclickable(query_image, caption="Current query image", max_width=720)
        with qcol2:
            st.markdown("### Query image aesthetic profile")
            show_aesthetic_profile(query_aesthetic_dict)

        experiment_choice = st.radio(
            "Choose one experiment to inspect",
            ["Atmosphere", "Texture / Brushwork", "Visual Rhythm", "Visual Temperament", "Aesthetic Affinity"],
            horizontal=True,
            key="active_aesthetic_experiment"
        )

        exclude_index = query_index if st.session_state.query_mode == "Select artwork from museum dataset" else None

        if experiment_choice == "Atmosphere":
            show_dimension_matches(
                "Atmosphere experiment",
                "Finds works with similar brightness, contrast, saturation, warmth and darkness ratio.",
                AESTHETIC_DIMENSIONS["Atmosphere"],
                query_aesthetic_raw,
                aesthetic_matrix_raw,
                top_k=3,
                exclude_index=exclude_index,
            )
            show_feature_metric_table(query_aesthetic_raw)

        elif experiment_choice == "Texture / Brushwork":
            show_dimension_matches(
                "Texture / brushwork proxy experiment",
                "Uses edge density and texture roughness as proxies for surface activity and brushwork-like visual texture.",
                AESTHETIC_DIMENSIONS["Texture / Brushwork"],
                query_aesthetic_raw,
                aesthetic_matrix_raw,
                top_k=3,
                exclude_index=exclude_index,
            )

        elif experiment_choice == "Visual Rhythm":
            show_dimension_matches(
                "Visual rhythm experiment",
                "Looks at directional balance and visual density as a way of approximating compositional movement.",
                AESTHETIC_DIMENSIONS["Visual Rhythm"],
                query_aesthetic_raw,
                aesthetic_matrix_raw,
                top_k=3,
                exclude_index=exclude_index,
            )

        elif experiment_choice == "Visual Temperament":
            show_dimension_matches(
                "Visual temperament experiment",
                "Combines all eleven computed proxies at once — the full union of atmosphere, texture/brushwork and visual rhythm sub-features shown in the profile above — rather than any single dimension in isolation.",
                AESTHETIC_DIMENSIONS["Visual Temperament"],
                query_aesthetic_raw,
                aesthetic_matrix_raw,
                top_k=3,
                exclude_index=exclude_index,
            )
            st.info("This is not a psychological reading of the artist. It is a bridge between computed proxies and human interpretation.")

        elif experiment_choice == "Aesthetic Affinity":
            st.markdown("### Custom Aesthetic Affinity Lens")
            st.write("This lens combines the sidebar weights for atmosphere, texture, rhythm and CNN visual affinity.")
            indices, scores = get_top_k_custom_aesthetic_lens(
                query_aesthetic_raw,
                aesthetic_matrix_raw,
                query_cnn_vector,
                features_dict["CNN embeddings"],
                top_k=top_k,
                exclude_index=exclude_index,
                atmosphere_weight=atmosphere_weight,
                texture_weight=texture_weight,
                rhythm_weight=rhythm_weight,
                cnn_weight=cnn_weight,
            )
            cols = st.columns(min(top_k, 5))
            for i, (idx, score) in enumerate(zip(indices, scores)):
                with cols[i % len(cols)]:
                    show_artwork_card(df, idx, score, "Aesthetic Affinity Lens")

    show_next_previous_buttons()
    app_footer()


# =========================
# Page: Compare Results
# =========================
elif page == "Compare Results":
    section_title("Compare algorithmic results", step=4, total=len(JOURNEY_PAGES), eyebrow="Comparison")
    query_image, query_index, query_aesthetic_raw, query_aesthetic_dict, query_cnn_vector, uploaded_features = get_active_query_objects()

    if query_image is None:
        empty_state("⇄", "No query image selected", "Go back to Query Image to select an artwork or upload one before comparing methods.")
        if st.button("Go to Query Image →", type="primary"):
            go_to_page("Query Image", rerun=True)
    else:
        st.markdown("""
        <div class="custom-card">
            <p>
                This page compares complete recommendation lists from different algorithmic lenses. Low overlap does not mean failure;
                it means the same image can be translated into different aesthetic pathways.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if (method_choice == "Aesthetic Affinity Lens" or method_choice == "Compare all methods") and not aesthetic_cache_ready:
            st.warning("Aesthetic Affinity Lens is disabled until aesthetic_proxy_features.csv is available. Colour, Pixel-level and CNN results still work.")

        if method_choice == "Compare all methods":
            comparison_results = {}
            for method_name, feature_matrix in features_dict.items():
                if method_name == "Aesthetic Affinity Lens" and not aesthetic_cache_ready:
                    continue
                indices, scores = get_results_for_active_query(method_name, feature_matrix, top_k)
                comparison_results[method_name] = (indices, scores)
                st.subheader(method_name)
                show_method_interpretation(method_name)
                cols = st.columns(min(top_k, 5))
                for i, (idx, score) in enumerate(zip(indices, scores)):
                    with cols[i % len(cols)]:
                        show_artwork_card(df, idx, score, method_name)
                st.markdown("---")

            st.subheader("Method overlap analysis")
            overlap_df = calculate_method_overlap(comparison_results)
            render_dark_table(overlap_df)
            if overlap_df["Shared recommendations"].sum() == 0:
                st.info("High algorithmic divergence: the lenses did not share exact same artworks in their top recommendations. This supports the argument that similarity is constructed differently by each representation.")
            else:
                st.info("Partial algorithmic agreement: some artworks appear across multiple lenses, suggesting overlapping but non-identical interpretations.")
        else:
            if method_choice == "Aesthetic Affinity Lens" and not aesthetic_cache_ready:
                st.warning("Please build or include the aesthetic feature cache before using the Aesthetic Affinity Lens.")
                show_next_previous_buttons()
                app_footer()
                st.stop()
            indices, scores = get_results_for_active_query(method_choice, features_dict[method_choice], top_k)
            st.subheader(method_choice)
            show_method_interpretation(method_choice)
            cols = st.columns(min(top_k, 5))
            for i, (idx, score) in enumerate(zip(indices, scores)):
                with cols[i % len(cols)]:
                    show_artwork_card(df, idx, score, method_choice)

    show_next_previous_buttons()
    app_footer()


# =========================
# Page: Reflection Board
# =========================
elif page == "Reflection Board":
    section_title("Similarity Reflection Board", step=5, total=len(JOURNEY_PAGES), eyebrow="Reflection")
    st.markdown("""
    <div class="highlight-box">
        This board collects the algorithmic matches that the user chooses to keep for the final report. It turns retrieval into a reflective creative process.
    </div>
    """, unsafe_allow_html=True)

    if len(st.session_state.saved_matches) == 0:
        empty_state("▤", "Your board is empty", "Use the “＋ Collect for report” button under any recommendation result to start building your reflection board.")
    else:
        st.write(f"Saved matches: {len(st.session_state.saved_matches)}")
        for i, item in enumerate(st.session_state.saved_matches):
            col_img, col_text = st.columns([1, 2])
            with col_img:
                if item["local_path"]:
                    display_image_fast(item["local_path"], use_container_width=True, max_width=480)
            with col_text:
                st.markdown(f"### {item['title']}")
                st.write(f"**Date:** {item['date']}")
                st.markdown(method_chip_html(item['method']), unsafe_allow_html=True)
                if item["score"] is not None:
                    st.write(f"**Similarity score:** {item['score']:.3f}")
                if st.button("Remove from board", key=f"remove_saved_{i}"):
                    st.session_state.saved_matches.pop(i)
                    st.rerun()
            st.markdown("---")

    st.session_state.reflection_notes = st.text_area(
        "Reflection notes",
        value=st.session_state.reflection_notes,
        height=180,
        placeholder="Why did you save these matches? Did they feel connected through atmosphere, brushwork, texture, rhythm, mood or visual temperament?"
    )

    show_next_previous_buttons()
    app_footer()


# =========================
# Page: Final Trace
# =========================
elif page == "Final Trace":
    section_title("Final Similarity Trace", step=6, total=len(JOURNEY_PAGES), eyebrow="Trace & export")
    st.markdown("""
    <div class="custom-card">
        <p>
            This page summarises the pathway from query image, to algorithmic lenses, to chosen matches, to human reflection.
        </p>
    </div>
    """, unsafe_allow_html=True)

    query_image, query_index, query_aesthetic_raw, query_aesthetic_dict, query_cnn_vector, uploaded_features = get_active_query_objects()
    if query_image is not None:
        display_pil_image_nonclickable(query_image, caption="Current query image", max_width=320)

    st.markdown("### Saved matches")
    if len(st.session_state.saved_matches) == 0:
        empty_state("▣", "Nothing collected yet", "Return to Compare Results or Aesthetic Experiments and collect matches before generating a report.")
    else:
        cols = st.columns(min(len(st.session_state.saved_matches), 4))
        for i, item in enumerate(st.session_state.saved_matches):
            with cols[i % len(cols)]:
                display_image_fast(item["local_path"], use_container_width=True, max_width=480)
                st.caption(f"{item['method']} · {item['score']:.3f}")

    st.session_state.selected_method_notes = st.text_area(
        "Which algorithmic lens felt most useful or meaningful?",
        value=st.session_state.selected_method_notes,
        height=120,
        placeholder="For example: atmosphere felt more emotional, texture felt closer to brushwork, CNN felt more subject-based..."
    )

    st.session_state.final_insight = st.text_area(
        "Final insight",
        value=st.session_state.final_insight,
        height=150,
        placeholder="What does this experiment suggest about aesthetic similarity beyond labels, creative exploration or algorithmic interpretation?"
    )

    st.markdown("### Generate Exploration Report")
    report_md = build_final_report_markdown(df)
    report_html = build_final_report_html(report_md)

    st.markdown("### Exploration Report Preview")
    escaped_report = html.escape(report_md)
    st.markdown(f'<div class="report-preview"><pre>{escaped_report}</pre></div>', unsafe_allow_html=True)

    download_col_1, download_col_2 = st.columns(2)
    with download_col_1:
        st.download_button(
            "Download report (.md)",
            data=report_md,
            file_name="aesthetic_similarity_final_trace.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with download_col_2:
        st.download_button(
            "Download report (.html)",
            data=report_html,
            file_name="aesthetic_similarity_final_trace.html",
            mime="text/html",
            use_container_width=True,
        )

    if st.button("Clear reflection board"):
        st.session_state.saved_matches = []
        st.session_state.reflection_notes = ""
        st.session_state.selected_method_notes = ""
        st.session_state.final_insight = ""
        st.rerun()

    show_next_previous_buttons()
    app_footer()


# =========================
# Page: Feature Space & Dataset
# =========================
elif page == "Feature Space & Dataset":
    section_title("Feature space visualisation", step=7, total=len(JOURNEY_PAGES), eyebrow="Dataset")
    st.markdown("""
    These maps use PCA to project each feature representation into two dimensions. They show how the same artwork collection
    is spatially reorganised when viewed through different computational features.
    """)

    selected_map = st.radio("Choose a feature space map", list(FEATURE_SPACE_PATHS.keys()), horizontal=True)
    selected_map_path = FEATURE_SPACE_PATHS[selected_map]
    if selected_map_path.exists():
        st.image(str(selected_map_path), caption=f"{selected_map}: PCA projection", use_container_width=True)
    else:
        st.warning(f"Feature space map not found: {selected_map_path}")

    section_title("Dataset-wide algorithmic agreement", eyebrow="Evidence")
    st.markdown("""
    <div class="custom-card">
        <p>
            The overlap table on <strong>Compare Results</strong> shows how much four algorithmic lenses agree
            for one query image — a demonstration. This panel runs the same overlap computation across a
            <em>sample</em> of query images and aggregates it, turning "these lenses diverge" from an anecdote
            into a distribution that can be reported with a mean, a spread and a sample size.
        </p>
    </div>
    """, unsafe_allow_html=True)

    cached_overlap_df = load_batch_overlap_cache()

    if cached_overlap_df is not None and len(cached_overlap_df) > 0:
        n_queries_cached = cached_overlap_df["query_index"].nunique()
        st.markdown(
            f'<div class="sidebar-status" style="margin:0 0 1rem 0;"><span class="dot"></span>'
            f'Cached analysis available — {n_queries_cached} query images</div>',
            unsafe_allow_html=True,
        )
        chart_img = render_batch_overlap_chart(cached_overlap_df)
        display_pil_image_nonclickable(chart_img, caption=None, max_width=900)
        st.markdown("#### Summary statistics")
        render_dark_table(summarise_batch_overlap(cached_overlap_df))
        st.caption(
            "mean_overlap is the average fraction of shared top-k recommendations between a pair of methods, "
            "averaged across all sampled queries. A low mean with a narrow spread is the strongest evidence "
            "that two lenses systematically construct different neighbourhoods, not just occasionally disagree."
        )

    st.markdown(
        '<div class="section-head" style="margin-top:1.8rem;">'
        '<div class="kicker">Run analysis</div>'
        '<h3 style="margin:0 0 4px 0;">Run or refresh the batch analysis</h3>'
        '<div class="rule"></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="custom-card" style="margin-bottom:1rem;">', unsafe_allow_html=True)
    st.caption(
        "This samples N artworks at random, computes top-k recommendations under every available method "
        "for each one, and records the pairwise overlap. Runs on the already-cached feature matrices, so "
        "it is fast even for a large sample."
    )
    sample_size = st.slider(
        "Number of query images to sample",
        min_value=10,
        max_value=min(200, len(df)),
        value=min(50, len(df)),
        step=10,
        key="batch_overlap_sample_size",
    )
    run_batch_clicked = st.button("Run batch overlap analysis", type="primary", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if run_batch_clicked:
        rng = np.random.default_rng(seed=42)
        sample_indices = rng.choice(len(df), size=sample_size, replace=False)
        compute_batch_overlap_stats(sample_indices, top_k=top_k, include_aesthetic=aesthetic_cache_ready)
        load_batch_overlap_cache.clear()
        st.rerun()

    section_title("Dataset overview", eyebrow="Archive")
    if DATASET_PREVIEW_PATH.exists():
        st.image(str(DATASET_PREVIEW_PATH), caption="Preview of the curated Rijksmuseum Dutch paintings dataset", use_container_width=True)

    st.markdown("""
    <div class="closing-card">
        <h2>From matching to interpretation</h2>
        <p>
            This prototype reframes image retrieval as an interpretive process. A similarity score can identify a computational neighbour,
            but it cannot fully explain why a match matters aesthetically, emotionally or creatively. User reflection is therefore part of the system.
        </p>
        <h3>Dissertation argument</h3>
        <p>
            Visual similarity in machine learning systems is not a fixed property waiting to be discovered. It is
            <em>mediated</em> — constructed through feature extraction, dataset boundaries and interface design, each
            step keeping some visual information and discarding the rest. By comparing algorithmic lenses, visualising
            their intermediate representations, and inviting users to save and reflect on selected matches, this
            prototype investigates how machine vision mediates the exploration of aesthetic similarity in digital
            art collections.
        </p>
    </div>
    """, unsafe_allow_html=True)

    show_next_previous_buttons()
    app_footer()


# Final scroll reset after the active page has rendered.
# This prevents Next/Previous from landing halfway down the newly selected page.
st.session_state._scroll_to_top = False