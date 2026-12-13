from dataclasses import dataclass, asdict
from datetime import datetime, timezone

@dataclass
class Decision:
    decision_type: str; alternatives: list; selected: str; constraints: list; score: float; risk: float; expected_benefit: str; actual_outcome: str='pending'; timestamp: str=''
    def record(self):
        self.timestamp=datetime.now(timezone.utc).isoformat(); return asdict(self)
