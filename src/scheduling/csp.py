from dataclasses import dataclass
from time import perf_counter

@dataclass
class ScheduleResult:
    assignments: dict[str,tuple[str,int]]; attempted: int; backtracks: int; seconds: float; feasible: bool; violations: list[str]

class FleetCSP:
    def __init__(self, parcels, vehicles, slots, travel_time, depot_capacity=2):
        self.parcels=parcels; self.vehicles=vehicles; self.slots=slots; self.travel_time=travel_time; self.depot_capacity=depot_capacity
        self.attempted=0; self.backtracks=0
    def valid(self,p,v,t,a):
        if not(p.window[0] <= t < p.window[1]): return False
        if p.special not in v.capabilities: return False
        if sum(x[0]==v.vehicle_id for x in a.values()) >= v.capacity: return False
        if sum(x[1]==t for x in a.values()) >= self.depot_capacity: return False
        return True
    def solve(self):
        started=perf_counter(); self.attempted=self.backtracks=0
        def visit(remaining,a):
            if not remaining:return dict(a)
            domains={p.parcel_id:[(v,t) for v in self.vehicles for t in self.slots if self.valid(p,v,t,a)] for p in remaining}
            p=min(remaining,key=lambda x:len(domains[x.parcel_id])); self.attempted+=1
            if not domains[p.parcel_id]: self.backtracks+=1; return None
            for v,t in domains[p.parcel_id]:
                a[p.parcel_id]=(v,t); result=visit([q for q in remaining if q is not p],a)
                if result:return result
                del a[p.parcel_id]; self.backtracks+=1
            return None
        answer=visit(self.parcels,{}); violations=[] if answer else ['No complete assignment satisfies all windows, capabilities, capacity and depot constraints.']
        return ScheduleResult(answer or {},self.attempted,self.backtracks,perf_counter()-started,bool(answer),violations)

def validate(result, parcels, vehicles):
    errors=[]
    for p in parcels:
        if p.parcel_id not in result: errors.append(f'{p.parcel_id} is unassigned')
    return errors
