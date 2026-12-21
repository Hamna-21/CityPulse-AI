"""Frontend configuration and shared application context."""
from dataclasses import dataclass
from pathlib import Path

from config import INSTANCE_ID

ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    "A · World Model",
    "B · Route Planning",
    "C · Rival Intelligence",
    "D · LLM Dispatcher",
    "E · Integration & Mission Control",
    "Analytics",
]


@dataclass(frozen=True)
class AppContext:
    grid: object
    start: tuple
    rival: tuple
    stops: list
    instance_id: str = INSTANCE_ID
