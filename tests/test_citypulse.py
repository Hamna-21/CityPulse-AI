import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.dispatcher.tools import validate_tool_call
from src.risk.bayesian import DelayRisk
from src.adversarial.search import RivalSearch

def test_dispatcher_rejects_empty_stops(): assert not validate_tool_call('plan_route', {'vehicle_id':'V1','stop_ids':[]})['valid']
def test_risk_probability_is_bounded():
    model=DelayRisk().fit(1000); assert 0 <= model.exact({'weather':True}) <= 1
def test_alpha_beta_equivalent_value():
    moves=lambda p:[(p[0]+1,p[1]),(p[0],p[1]+1)]; search=RivalSearch(moves,(2,2),2); a=search.choose((0,0),(1,1),False); b=search.choose((0,0),(1,1),True); assert a.value==b.value
