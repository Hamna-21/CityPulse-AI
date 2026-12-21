"""Read project parameters from results/project/instance.json (never hard-coded).

Set the environment variable AEGIS_INSTANCE to another JSON file to rerun with
one changed parameter (viva). The file has the same layout as oel_instance.py --project.
"""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "results" / "project" / "instance.json"


def load_params():
    """Return (oel_part, project_part) dictionaries from the instance file."""
    path = Path(os.environ.get("AEGIS_INSTANCE", DEFAULT_PATH))
    # utf-8-sig also accepts a file written by PowerShell with a BOM
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return data["oel_instance"], data["project_extension"]


def seed_base(cms_ids):
    """Deterministic seed made from the CMS IDs of all members."""
    key = "|".join(sorted(cms_ids))
    return int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)
