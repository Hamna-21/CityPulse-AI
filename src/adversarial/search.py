from dataclasses import dataclass
from math import inf

@dataclass
class SearchStats:
    value: float; action: tuple[int,int]; nodes: int; pruned: int

class RivalSearch:
    def __init__(self, legal_moves, goal, depth=3): self.moves=legal_moves; self.goal=goal; self.depth=depth
    def evaluate(self, vehicle, rival, completed=0, energy=100, safety=1):
        d=lambda a,b: abs(a[0]-b[0])+abs(a[1]-b[1])
        return -3*d(vehicle,self.goal)+2*d(vehicle,rival)+.02*energy+4*completed+5*safety-(30 if vehicle==rival else 0)
    def _search(self,v,r,d,max_turn,a,b,alpha_beta,stats):
        stats['nodes']+=1
        if d==0 or v==self.goal or v==r: return self.evaluate(v,r)
        values=[]
        if max_turn:
            value=-inf
            for nxt in self.moves(v):
                value=max(value,self._search(nxt,r,d-1,False,a,b,alpha_beta,stats)); a=max(a,value)
                if alpha_beta and b<=a: stats['pruned']+=1; break
            return value
        value=inf
        for nxt in self.moves(r):
            value=min(value,self._search(v,nxt,d-1,True,a,b,alpha_beta,stats)); b=min(b,value)
            if alpha_beta and b<=a: stats['pruned']+=1; break
        return value
    def choose(self, vehicle, rival, alpha_beta=True):
        stats={'nodes':0,'pruned':0}; best=vehicle; value=-inf
        for nxt in self.moves(vehicle):
            score=self._search(nxt,rival,self.depth-1,False,-inf,inf,alpha_beta,stats)
            if score>value: value,best=score,nxt
        return SearchStats(value,best,stats['nodes'],stats['pruned'])
