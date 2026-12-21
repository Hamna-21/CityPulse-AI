"""AEGIS Streamlit application shell."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UI_DIR = str(Path(__file__).resolve().parent)
sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != Path(UI_DIR)]
sys.path.insert(0, str(ROOT))

import streamlit as st
import numpy as np

from common import MEMBERS, stamp
from config import CMS_IDS
from oel_instance import make_instance
from ui.backend import (INSTANCE, make_edges, make_problem, load_ui_grid, plan,
                        read_csv, run_search)
from ui.components import inject_styles, masthead
from ui.config import AppContext, PAGES
from ui.pages import render


def build_context():
    instance, grid = make_instance(CMS_IDS)
    start = tuple(instance["start"])
    stops = [tuple(stop) for stop in instance["delivery_stops"]]
    free_cells = [tuple(cell) for cell in np.argwhere(grid >= 0)]
    farthest = max(abs(cell[0] - start[0]) + abs(cell[1] - start[1])
                   for cell in free_cells)
    rival = min(cell for cell in free_cells
                if abs(cell[0] - start[0]) + abs(cell[1] - start[1]) == farthest)
    from ui import backend
    backend.INSTANCE = instance
    backend.INSTANCE_ID = instance["instance_id"]
    return AppContext(grid, start, rival, stops)


def main():
    st.set_page_config(page_title="CityPulse AI | Smart City Delivery Control Tower", page_icon="🚦", layout="wide")
    inject_styles()
    ctx = build_context()
    masthead(MEMBERS, ctx.instance_id)
    st.caption(f"Instance {ctx.instance_id} | {stamp()}")
    chapters = ["06 Live Fleet Operations", "00 Control Tower", "01 The World", "02 The Search", "03 The Rival", "04 The Dispatcher", "05 The Evidence"]
    st.session_state.setdefault("citypulse_chapter", "06 Live Fleet Operations")
    if "citypulse_show_operations" in st.session_state and st.session_state.pop("citypulse_show_operations"):
        from ui.pages import company_operations
        company_operations(ctx)
        st.caption(stamp() + f" | instance_id: {INSTANCE['instance_id']}")
        return
    if st.session_state.get("citypulse_show_live"):
        st.session_state.pop("citypulse_show_live")
        st.session_state["citypulse_chapter"] = "06 Live Fleet Operations"
    if "citypulse_next_chapter" in st.session_state:
        st.session_state["citypulse_chapter"] = st.session_state.pop("citypulse_next_chapter")
    chapter = st.radio("Research chapters", chapters, horizontal=True, label_visibility="collapsed", key="citypulse_chapter")
    if chapter == "00 Control Tower":
        st.markdown('<div class="home-project">CS-370 · SEMESTER PROJECT</div>', unsafe_allow_html=True)
        cards = [
            ("operations", "🚚", "Fleet Scheduling", "Inspect daily assignments and stress-test status."),
            ("operations", "⛨", "Risk Intelligence", "Review learned Bayesian risk queries and route comparison."),
            ("03 The Rival", "⚔", "Rival Agent", "Compare Minimax and Alpha-Beta decisions."),
            ("04 The Dispatcher", "▣", "AI Dispatcher", "Submit a natural-language request to the configured LLM interface."),
        ]
        rows = st.columns(2)
        for i, (target, icon, title, description) in enumerate(cards):
            with rows[i % 2]:
                st.markdown(f'<div class="home-card"><div class="home-icon">{icon}</div><h3>{title}</h3><p>{description}</p></div>', unsafe_allow_html=True)
                if st.button("Open section", key=f"home_{i}", use_container_width=True):
                    if target == "operations":
                        st.session_state["citypulse_show_operations"] = True
                    else:
                        st.session_state["citypulse_next_chapter"] = target
                    st.rerun()
        if st.button("▶  Run Daily Simulation", type="primary", key="home_run_day", use_container_width=True):
            st.session_state["citypulse_show_live"] = True
            st.session_state["citypulse_run_live_now"] = True
            st.rerun()
        st.caption("Use the navigation above to open each control tower section.")
        st.caption(stamp() + f" | instance_id: {INSTANCE['instance_id']}")
        return
    if chapter == "06 Live Fleet Operations":
        from ui.pages import live_fleet_operations
        live_fleet_operations(ctx)
        return
    page = PAGES[chapters.index(chapter) - 2]
    if chapter == "05 The Evidence":
        section = st.radio("Research record", ["Experiment results", "Mission playback"], horizontal=True,
                           key="citypulse_evidence_view")
        page = "Analytics" if section == "Experiment results" else PAGES[4]
    render(page, ctx)
    st.caption(stamp() + f" | instance_id: {INSTANCE['instance_id']}")


if __name__ == "__main__":
    main()


__all__ = ["INSTANCE", "make_edges", "make_problem", "load_ui_grid", "plan",
           "read_csv", "run_search", "build_context", "main"]
