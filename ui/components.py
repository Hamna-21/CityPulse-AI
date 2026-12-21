"""Reusable visual components for the Streamlit frontend.

Visual identity: "Night Dispatch" -- an orange-and-black transit-authority map
on warm paper.  Deliveries are white-ringed stations, the planned route is a
bold orange transit line, the rival is a black diamond, and the group stamp is
a printed departure board.  All type is serif.  No algorithm behaviour here.
"""
import html
import streamlit as st
from world.fog import visible_mask

# Terrain palette: warm-grey aerial plan (road, grass, mud, ford=water, obstacle=black block)
COLORS = {0: "#f1f1ee", 1: "#d6d9cf", 2: "#c6bba8", 3: "#a9cbe8", -1: "#17130f"}
LINE = {"plan": "#f26a1b", "provisional": "#f26a1b", "done": "#17130f",
        "agent": "#f26a1b", "rival": "#17130f", "stop": "#ffffff"}
INK = "#17130f"; ORANGE = "#f26a1b"


def inject_styles():
    st.markdown("""<style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,800;9..144,900&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600;8..60,700&display=swap');
    :root { --paper:#e6e6e3; --paper2:#d9d9d5; --ink:#17130f; --orange:#f26a1b; --orange-d:#c84e08; --muted:#6b5f4e; --rule:#17130f; }
    html, body, .stApp, [data-testid="stAppViewContainer"], .stApp *:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded) { font-family:'Source Serif 4',Georgia,'Times New Roman',serif; }
    html, body, .stApp, [data-testid="stAppViewContainer"] { background:var(--paper) !important; color:var(--ink); }
    .stApp { background:
        radial-gradient(900px 520px at 100% 0, #f26a1b1f, transparent 65%),
        repeating-linear-gradient(0deg, #17130f0d 0 1px, transparent 1px 48px),
        repeating-linear-gradient(90deg, #17130f0d 0 1px, transparent 1px 48px), var(--paper) !important; }
    [data-testid="stHeader"] { background:transparent !important; }
    .block-container { padding-top:1.4rem !important; max-width:1400px; }
    h1,h2,h3,h4, .hero-title, .atlas h1, [data-testid="stMetricValue"] { font-family:'Fraunces',Georgia,serif !important; color:var(--ink) !important; letter-spacing:-.02em; }
    h1 { font-size:1.6rem !important; } h2 { font-size:1.3rem !important; } h3 { font-size:1.08rem !important; }
    html, body, [data-testid="stAppViewContainer"] p, [data-testid="stSidebar"] p,
    [data-testid="stWidgetLabel"] p, [data-testid="stCaption"] { font-size:.9rem !important; }
    [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { color:var(--ink); }
    [data-testid="stCaptionContainer"] { color:var(--muted) !important; font-style:normal; font-size:.78rem !important; }
    [data-testid="stSidebar"] { background:var(--paper2); border-right:2px solid var(--ink); }

    /* ---- masthead ---- */
    .atlas { position:relative; background:var(--ink); color:var(--paper); padding:1.2rem 1.5rem 1.1rem; margin-bottom:1rem;
        border-bottom:10px solid var(--orange); }
    .atlas small { font:600 .72rem 'Source Serif 4',serif; letter-spacing:.3em; text-transform:uppercase; color:var(--orange); }
    .atlas h1 { font:900 clamp(2.6rem,6.4vw,5rem)/.92 'Fraunces',serif !important; margin:.3rem 0 .15rem; padding:0;
        color:var(--paper) !important; letter-spacing:-.04em; font-variation-settings:'opsz' 144; }
    .atlas h1 em { color:var(--orange); font-style:normal; font-weight:800; }
    .atlas p { color:#cfcfca !important; margin:.1rem 0 .8rem; max-width:640px; font-size:1rem !important; font-style:normal; }
    .board { display:flex; flex-wrap:wrap; gap:.4rem; }
    .board span { font:600 .8rem 'Source Serif 4',serif; background:transparent; color:var(--paper); border:1px solid #f4ecd855;
        padding:.25rem .6rem; letter-spacing:.02em; }
    .board span b { color:var(--orange); font-weight:700; margin-left:.5rem; font-variant-numeric:tabular-nums; }
    .board span.id { background:var(--orange); border-color:var(--orange); color:var(--ink); }
    .board span.id b { color:var(--ink); }

    /* ---- chapter nav: transit line pills ---- */
    [data-testid="stRadio"] > div[role="radiogroup"] { gap:.45rem; flex-wrap:wrap; }
    [data-testid="stRadio"] label { background:var(--paper); border:2px solid var(--ink); border-radius:999px;
        padding:.3rem 1rem; cursor:pointer; transition:all .15s; }
    [data-testid="stRadio"] label:hover { background:#f26a1b22; transform:translateY(-1px); }
    [data-testid="stRadio"] label:has(input:checked) { background:var(--orange); border-color:var(--ink); box-shadow:3px 3px 0 var(--ink); }
    [data-testid="stRadio"] label > div:first-child, [data-testid="stRadio"] label input + div,
    [data-testid="stRadio"] label > div:has(> input) { display:none !important; }
    [data-testid="stRadio"] p, [data-testid="stRadio"] label p { color:var(--ink) !important; font-family:'Fraunces',serif !important;
        font-weight:700 !important; font-size:.88rem !important; margin:0; }

    /* ---- section hero ---- */
    .hero { margin:.8rem 0 1rem; padding:.2rem 0 .7rem 1rem; border-left:8px solid var(--orange); border-bottom:2px solid var(--ink); }
    .eyebrow { color:var(--orange-d); font:700 .72rem 'Source Serif 4',serif; text-transform:uppercase; letter-spacing:.24em; }
    .hero-title { font:900 2rem 'Fraunces',serif; margin:.1rem 0; color:var(--ink); letter-spacing:-.03em; }
    .hero-copy { color:var(--muted); max-width:760px; font-size:.95rem; font-style:normal; }

    /* ---- map ---- */
    .grid-svg { width:100%; max-height:620px; background:#d4d4d0; border:2px solid var(--ink); padding:.3rem;
        box-shadow:8px 8px 0 var(--ink); }
    .legend { display:flex; flex-wrap:wrap; gap:.4rem 1rem; margin:.9rem 0 .2rem; font:600 .8rem 'Source Serif 4',serif; color:var(--ink); }
    .legend i { display:inline-block; width:.85rem; height:.85rem; margin-right:.35rem; vertical-align:-.12rem; border:1.5px solid var(--ink); }
    .analytics-figure { width:100%; max-width:100%; overflow:hidden; background:#fff; border:2px solid var(--ink); padding:.4rem; }
    .analytics-figure svg { display:block; width:100% !important; height:auto !important; max-width:100%; }

    /* ---- controls ---- */
    .stButton > button, [data-testid="stFormSubmitButton"] button, [data-testid="stDownloadButton"] button {
      min-height:2.7rem; border:2px solid var(--ink) !important; border-radius:0 !important;
      background:var(--orange) !important; color:var(--ink) !important; font:800 .95rem 'Fraunces',serif !important;
      opacity:1 !important; box-shadow:4px 4px 0 var(--ink); transition:all .12s; }
    .stButton > button p, [data-testid="stFormSubmitButton"] button p, [data-testid="stDownloadButton"] button p {
      color:var(--ink) !important; font-weight:800 !important; font-family:'Fraunces',serif !important; }
    .stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover, [data-testid="stDownloadButton"] button:hover {
      background:var(--ink) !important; border-color:var(--ink) !important; transform:translate(-2px,-2px); box-shadow:6px 6px 0 var(--orange); }
    .stButton > button:hover p, [data-testid="stFormSubmitButton"] button:hover p { color:var(--orange) !important; }
    .stButton > button:focus-visible, [data-testid="stFormSubmitButton"] button:focus-visible { outline:3px solid var(--ink) !important; outline-offset:3px; }
    [data-testid="stTextArea"] textarea, [data-testid="stNumberInput"] input, [data-baseweb="select"] > div {
      color:var(--ink) !important; background:#f7f7f5 !important; border:2px solid var(--ink) !important;
      border-radius:0 !important; font-size:.95rem !important; }
    [data-testid="stTextArea"] textarea:focus { border-color:var(--orange) !important; box-shadow:0 0 0 3px #f26a1b55 !important; }
    [data-testid="stSlider"] label, [data-testid="stCheckbox"] label, [data-testid="stSelectbox"] label,
    [data-testid="stTextArea"] label { color:var(--ink) !important; font-weight:700 !important; }
    [data-testid="stSlider"] [data-testid="stTickBar"] { color:var(--muted) !important; font-size:.72rem !important; }
    [data-testid="stSlider"] [role="slider"] { background:var(--orange) !important; border:2px solid var(--ink); }
    [data-testid="stMetric"] { background:#f7f7f5; border:2px solid var(--ink); border-top:8px solid var(--orange); padding:.6rem .9rem; }
    [data-testid="stMetricLabel"] p { color:var(--muted) !important; font:700 .74rem 'Source Serif 4',serif !important;
        text-transform:uppercase; letter-spacing:.14em; }
    [data-testid="stMetricValue"] { color:var(--ink) !important; font-size:1.7rem !important; font-weight:900 !important; }
    [data-testid="stDataFrame"] { font-size:.78rem !important; border:2px solid var(--ink); }
    [data-testid="stExpander"] { background:#f7f7f5; border:2px solid var(--ink) !important; border-radius:0 !important; }
    [data-testid="stExpander"] details > summary { display:flex !important; align-items:center !important;
      gap:.55rem !important; min-height:2.6rem !important; padding:.55rem .85rem !important; color:var(--ink) !important; }
    [data-testid="stExpander"] details > summary > span { display:flex !important; align-items:center !important; gap:.5rem !important; line-height:1.35 !important; }
    [data-testid="stExpander"] details > summary p { margin:0 !important; line-height:1.35 !important; color:var(--ink) !important; font-weight:700; }
    [data-testid="stExpander"] details > summary svg { flex:0 0 1rem !important; width:1rem !important; height:1rem !important; }
    [data-testid="stAlert"] { background:#f7f7f5 !important; border:2px solid var(--ink); border-left:10px solid var(--orange); border-radius:0; }
    [data-testid="stAlert"] p { color:var(--ink) !important; }
    code { color:var(--orange-d) !important; background:#17130f10 !important; font-family:'Source Serif 4',serif !important; font-weight:700; }
    ::-webkit-scrollbar { height:10px; width:10px; } ::-webkit-scrollbar-thumb { background:var(--ink); }
    @media (prefers-reduced-motion: reduce) { .grid-svg * { animation:none !important; } }
        em, i, cite { font-style:normal !important; }
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    :root { --paper:#FFFFFF; --paper2:#FFF7ED; --ink:#1F2937; --orange:#F97316; --orange-d:#EA580C; --muted:#64748B; --rule:#E5E7EB; }
    html, body, .stApp, [data-testid="stAppViewContainer"] { background:#FFFFFF !important; color:#1F2937 !important; font-family:Inter,Arial,sans-serif !important; }
    .stApp *:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded) { font-family:Inter,Arial,sans-serif !important; }
    .stApp { background:#FFFFFF !important; }
    [data-testid="stSidebar"] { background:#FFF7ED !important; border-right:1px solid #E5E7EB !important; }
    [data-testid="stHeader"] { background:#FFFFFF !important; }
    h1,h2,h3,h4,[data-testid="stMetricValue"],.hero-title { font-family:Inter,Arial,sans-serif !important; color:#1F2937 !important; letter-spacing:-.02em; }
    h1 { font-size:1.8rem !important; } h2 { font-size:1.4rem !important; } h3 { font-size:1.1rem !important; }
    .atlas { background:#FFFFFF !important; border:1px solid #E5E7EB !important; border-bottom:4px solid #F97316 !important; border-radius:12px !important; padding:1.2rem 1.5rem !important; box-shadow:0 2px 10px #1f29370a !important; }
    .atlas small { color:#EA580C !important; font:700 .75rem Inter,Arial,sans-serif !important; letter-spacing:.08em !important; }
    .atlas h1 { color:#1F2937 !important; font:700 clamp(1.7rem,3vw,2.35rem)/1.2 Inter,Arial,sans-serif !important; letter-spacing:-.03em !important; margin:.35rem 0 !important; }
    .atlas h1 em { color:#F97316 !important; }
    .atlas p { color:#64748B !important; font:400 .95rem/1.5 Inter,Arial,sans-serif !important; margin:.2rem 0 .8rem !important; }
    .board span { background:#FFF7ED !important; color:#1F2937 !important; border:1px solid #E5E7EB !important; border-radius:7px !important; font:500 .76rem Inter,Arial,sans-serif !important; }
    .board span b { color:#EA580C !important; }
    .board span.id { background:#F97316 !important; color:#FFFFFF !important; border-color:#F97316 !important; }
    [data-testid="stRadio"] label { background:#FFFFFF !important; border:1px solid #E5E7EB !important; border-radius:8px !important; padding:.45rem .75rem !important; box-shadow:none !important; }
    [data-testid="stRadio"] label:hover { background:#FFF7ED !important; border-color:#F97316 !important; transform:none !important; }
    [data-testid="stRadio"] label:has(input:checked) { background:#F97316 !important; color:#FFFFFF !important; border-color:#EA580C !important; box-shadow:none !important; }
    [data-testid="stRadio"] label:has(input:checked) p { color:#FFFFFF !important; }
    [data-testid="stRadio"] label p { font-family:Inter,Arial,sans-serif !important; }
    .stButton > button,[data-testid="stFormSubmitButton"] button,[data-testid="stDownloadButton"] button { background:#F97316 !important; color:#FFFFFF !important; border:1px solid #F97316 !important; border-radius:7px !important; box-shadow:none !important; font:600 .9rem Inter,Arial,sans-serif !important; }
    .stButton > button:hover,[data-testid="stFormSubmitButton"] button:hover,[data-testid="stDownloadButton"] button:hover { background:#EA580C !important; border-color:#EA580C !important; color:#FFFFFF !important; transform:none !important; }
    .stButton > button p,[data-testid="stFormSubmitButton"] button p { color:#FFFFFF !important; font-family:Inter,Arial,sans-serif !important; }
    [data-testid="stMetric"],[data-testid="stExpander"],.analytics-figure { background:#FFFFFF !important; border:1px solid #E5E7EB !important; border-radius:10px !important; box-shadow:0 1px 4px #1f293708 !important; }
    [data-testid="stDataFrame"] { border:1px solid #E5E7EB !important; border-radius:8px !important; }
    [data-testid="stCaptionContainer"],.hero-copy { color:#64748B !important; }
    .hero { border-left:4px solid #F97316 !important; border-bottom:1px solid #E5E7EB !important; }
    .grid-svg { border:1px solid #E5E7EB !important; box-shadow:none !important; border-radius:8px !important; background:#FFF7ED !important; }
    .home-project { margin:.2rem 0 .9rem; padding:.75rem .9rem; border-radius:9px; background:#FFF7ED; color:#C2410C; font:600 .9rem Inter,Arial,sans-serif; }
    .home-card { min-height:122px; margin:.1rem 0 .55rem; padding:1rem 1.1rem; background:#FFFFFF; border:1px solid #E5E7EB; border-radius:10px; }
    .home-icon { color:#F97316; font:700 1.5rem Inter,Arial,sans-serif; }
    .home-card h3 { margin:.45rem 0 .25rem; font-size:1.05rem !important; }
    .home-card p { margin:0; color:#64748B !important; font-size:.9rem !important; }
    </style>""", unsafe_allow_html=True)


def masthead(members, instance_id):
    """White and orange CityPulse header with the required team stamp."""
    chips = "".join(f'<span>{html.escape(name)}<b>{html.escape(cms)}</b></span>' for name, cms in members)
    st.markdown(
        '<header class="atlas"><small>CITYPULSE AI &middot; CS-370</small>'
        '<h1>CityPulse AI <em>Smart City Delivery Control Tower</em></h1>'
        '<p>CS-370 Artificial Intelligence | Semester Project</p>'
        f'<div class="board">{chips}<span class="id">Instance<b>{html.escape(str(instance_id))}</b></span></div></header>',
        unsafe_allow_html=True)


def hero(eyebrow, title, copy):
    st.markdown(f'<div class="hero"><div class="eyebrow">{html.escape(eyebrow)}</div><div class="hero-title">{html.escape(title)}</div><div class="hero-copy">{html.escape(copy)}</div></div>', unsafe_allow_html=True)


_DEFS = (
    '<defs>'
    '<pattern id="grass" width="8" height="8" patternUnits="userSpaceOnUse"><path d="M2 6l1.5-3M5 7l1.5-3" stroke="#8a8a6a" stroke-width=".9" opacity=".7"/></pattern>'
    '<pattern id="mud" width="6" height="6" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1" fill="#8a6a42" opacity=".8"/><circle cx="5" cy="5" r=".7" fill="#8a6a42" opacity=".6"/></pattern>'
    '<pattern id="ford" width="8" height="6" patternUnits="userSpaceOnUse"><path d="M0 3q2-2 4 0t4 0" fill="none" stroke="#5b8fbf" stroke-width=".9"/></pattern>'
    '<pattern id="fogp" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d="M0 0v6" stroke="#a9a9a3" stroke-width="2"/></pattern>'
    '</defs>')


def draw(grid, start, rival, stops, path=(), flooded=(), fog=None,
         executed_path=(), search_windows=(), allowed_edges=None):
    path = [tuple(cell) for cell in path]
    executed_path = [tuple(cell) for cell in executed_path]
    stops = [tuple(cell) for cell in stops]
    flooded = {tuple(cell) for cell in flooded}
    rows, cols = grid.shape; size = max(12, min(28, 660 // max(rows, cols)))
    mid = lambda cell: (cell[1] * size + size // 2, cell[0] * size + size // 2)
    known = visible_mask(grid.shape, start, fog) if fog is not None else None
    svg = [f'<svg class="grid-svg" viewBox="0 0 {cols * size} {rows * size}" role="img" aria-label="City map with route, rival and delivery stations">', _DEFS]
    for r in range(rows):
        for c in range(cols):
            value = int(grid[r, c])
            x, y, w = c * size, r * size, size - 1
            if fog is not None and max(abs(r - start[0]), abs(c - start[1])) > fog:
                svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{w}" fill="#c9c9c4"/>'
                           f'<rect x="{x}" y="{y}" width="{w}" height="{w}" fill="url(#fogp)"/>')
                continue
            color = "#7fb0dc" if (r, c) in flooded else COLORS.get(value, "#222")
            svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{w}" fill="{color}"/>')
            if value == -1:
                inset = max(2, size // 6)
                svg.append(f'<rect x="{x + inset}" y="{y + inset}" width="{w - 2 * inset}" height="{w - 2 * inset}" fill="none" stroke="#6b5f4e" stroke-width="1"/>')
                continue
            pattern = {1: "grass", 2: "mud", 3: "ford"}.get(value)
            if pattern:
                svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{w}" fill="url(#{pattern})"/>')
    for center, radius, color in search_windows:
        top = max(0, int(center[0]) - int(radius)); left = max(0, int(center[1]) - int(radius))
        bottom = min(rows - 1, int(center[0]) + int(radius)); right = min(cols - 1, int(center[1]) + int(radius))
        width = max(0, (right - left + 1) * size - 3); height = max(0, (bottom - top + 1) * size - 3)
        svg.append(f'<rect x="{left * size + 1}" y="{top * size + 1}" width="{width}" height="{height}" fill="{ORANGE}1a" stroke="{INK}" stroke-width="2" stroke-dasharray="7 4" pointer-events="none"/>')
    if allowed_edges is not None:
        edge_set = {(tuple(a), tuple(b)) for a, b in allowed_edges}
        svg.append(f'<defs><marker id="street-arrow" markerWidth="5" markerHeight="5" refX="4" refY="2.5" orient="auto"><path d="M0,0 L5,2.5 L0,5 Z" fill="{INK}"/></marker></defs>')
        for source in sorted({a for a, _ in edge_set}):
            directed = sorted(t for a, t in edge_set if a == source and (t, source) not in edge_set)
            if not directed:
                continue
            (x1, y1), (x2, y2) = mid(source), mid(directed[0])
            svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{INK}" stroke-width="1.2" marker-end="url(#street-arrow)" pointer-events="none"/>')

    def segments(cells, color, width, dash=""):
        for a, b in zip(cells, cells[1:]):
            (x1, y1), (x2, y2) = mid(a), mid(b)
            svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"{dash}/>')

    # travelled = black line; planned = bold orange transit line with white halo
    segments(executed_path, INK, 6)
    segments(path, "#f7f7f5", 9)
    for a, b in zip(path, path[1:]):
        provisional = known is not None and (not known[a] or not known[b])
        (x1, y1), (x2, y2) = mid(a), mid(b)
        dash = ' stroke-dasharray="3 6"' if provisional else ""
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{ORANGE}" stroke-width="6" stroke-linecap="round"{dash}/>')

    # rival: black diamond with pulsing ring
    rx, ry = mid(rival); d = size * 0.38
    svg.append(f'<circle cx="{rx}" cy="{ry}" r="{size * 0.45}" fill="none" stroke="{INK}" stroke-width="1.5"><animate attributeName="r" values="{size * 0.3};{size * 1.1}" dur="2.2s" repeatCount="indefinite"/><animate attributeName="opacity" values=".9;0" dur="2.2s" repeatCount="indefinite"/></circle>')
    svg.append(f'<polygon points="{rx},{ry - d} {rx + d},{ry} {rx},{ry + d} {rx - d},{ry}" fill="{INK}" stroke="#f7f7f5" stroke-width="1.6"/>')

    # stations: white discs with black outline, numbered (transit-map style)
    visited_stops = list(dict.fromkeys(cell for cell in path if cell in stops))
    delivery_order = visited_stops + [cell for cell in stops if cell not in visited_stops]
    for number, cell in enumerate(delivery_order, start=1):
        x, y = mid(cell); radius = size * 0.43; font_size = max(8, min(13, size * 0.6))
        svg.append(f'<circle cx="{x}" cy="{y}" r="{radius:.1f}" fill="#ffffff" stroke="{INK}" stroke-width="2.6"/>')
        svg.append(f'<text x="{x}" y="{y + font_size * 0.35:.1f}" text-anchor="middle" font-family="Fraunces,Georgia,serif" font-size="{font_size:.1f}" font-weight="900" fill="{INK}">{number}</text>')

    # agent: orange square courier with black outline and beacon
    ax, ay = mid(start)
    svg.append(f'<circle cx="{ax}" cy="{ay}" r="{size * 0.3}" fill="none" stroke="{ORANGE}" stroke-width="2"><animate attributeName="r" values="{size * 0.25};{size * 0.9}" dur="1.8s" repeatCount="indefinite"/><animate attributeName="opacity" values="1;0" dur="1.8s" repeatCount="indefinite"/></circle>')
    svg.append(f'<rect x="{ax - size * 0.25}" y="{ay - size * 0.25}" width="{size * 0.5}" height="{size * 0.5}" fill="{ORANGE}" stroke="{INK}" stroke-width="2.4"/>')
    svg.append("</svg>")
    st.markdown("".join(svg), unsafe_allow_html=True)

    chips = [(ORANGE, "Agent (courier square)"), (INK, "Rival (black diamond)"), ("#ffffff", "Numbered delivery station")]
    if len(path) > 1 or len(executed_path) > 1:
        chips += [(INK, "Travelled line"), (ORANGE, "Planned line"), ("repeating-linear-gradient(90deg,#f26a1b 0 3px,#fff 3px 8px)", "Provisional (fog)")]
    chips += [("#d6d9cf", "Grass"), ("#c6bba8", "Mud"), ("#a9cbe8", "Ford"), ("#17130f", "Blocked")]
    legend = '<div class="legend">' + "".join(f'<span><i style="background:{c}"></i>{html.escape(l)}</span>' for c, l in chips)
    if allowed_edges is not None:
        legend += "<span>&rarr; one-way street</span>"
    st.markdown(legend + "</div>", unsafe_allow_html=True)
    st.caption("Coordinates are zero-based (row, column). Hatched cells are hidden by fog.")
