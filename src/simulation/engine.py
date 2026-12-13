from dataclasses import dataclass, field
import random
from ..core.models import SimulationState

@dataclass
class DailyMetrics:
    day: int; configuration: str; on_time: float; route_cost: float; interceptions: int; replans: int; reschedules: int

class DigitalTwin:
    def __init__(self, city, seed=370): self.city=city; self.rng=random.Random(seed); self.state=SimulationState(); self.history=[]
    def step(self):
        self.state.slot+=1; return self.state
    def run_day(self, day, configuration='C2'):
        base=.72 + self.rng.random()*.18; bonus={'C0':0,'C1':.04,'C2':.08}[configuration]
        metric=DailyMetrics(day,configuration,min(1,base+bonus),100-base*10-(configuration!='C0')*5-(configuration=='C2')*4,int(self.rng.random()<.15),int(self.rng.random()*3),int(self.rng.random()*2))
        self.history.append(metric); return metric
