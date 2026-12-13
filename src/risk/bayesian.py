import random
from dataclasses import dataclass

@dataclass
class RiskQuery:
    evidence: dict; probability: float; samples: int; method: str

class DelayRisk:
    def __init__(self, seed=370): self.rng=random.Random(seed); self.rows=[]
    def fit(self,n=5000):
        self.rows=[]
        for _ in range(n):
            weather=self.rng.random()<.30; rush=self.rng.random()<.45; cause1=self.rng.random()<.20; cause2=self.rng.random()<.15
            congestion=weather and self.rng.random()<.55 or rush and self.rng.random()<.72 or cause1
            delay=(congestion and self.rng.random()<.65) or (cause2 and self.rng.random()<.60)
            self.rows.append({'weather':weather,'rush_hour':rush,'cause1':cause1,'cause2':cause2,'congestion':congestion,'delay':delay})
        return self
    def exact(self,evidence):
        matches=[r for r in self.rows if all(r[k]==v for k,v in evidence.items())]
        return sum(r['delay'] for r in matches)/len(matches) if matches else 0.0
    def rejection_sample(self,evidence,n):
        accepted=[]; attempts=0
        while len(accepted)<n and attempts<n*100:
            attempts+=1; self.fit(1); row=self.rows[-1]
            if all(row[k]==v for k,v in evidence.items()): accepted.append(row['delay'])
        return sum(accepted)/len(accepted) if accepted else 0.0
    def query(self,evidence): return RiskQuery(evidence,self.exact(evidence),len(self.rows),'counting exact')
