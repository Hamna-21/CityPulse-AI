from dataclasses import dataclass, field
from typing import Literal

Cell = tuple[int, int]

@dataclass
class Parcel:
    parcel_id: str
    destination: Cell
    priority: int = 2
    special: Literal['standard','fragile','cold_chain','hazmat'] = 'standard'
    window: tuple[int,int] = (0, 10)
    status: str = 'pending'
    assigned_vehicle: str | None = None

@dataclass
class Vehicle:
    vehicle_id: str
    position: Cell
    capacity: int = 6
    capabilities: set[str] = field(default_factory=lambda: {'standard'})
    battery: float = 100.0
    route: list[Cell] = field(default_factory=list)
    completed: int = 0

@dataclass
class SimulationState:
    slot: int = 0
    parcels: dict[str, Parcel] = field(default_factory=dict)
    vehicles: dict[str, Vehicle] = field(default_factory=dict)
    incidents: list[dict] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    paused: bool = True
