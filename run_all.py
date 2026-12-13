"""Reproduce CityPulse AI's official instance-driven evidence."""
import csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MEMBERS
from src.core.instance import load_city
from src.core.models import Parcel, Vehicle
from src.routing.engine import plan
from src.scheduling.csp import FleetCSP
from src.risk.bayesian import DelayRisk
from src.simulation.engine import DigitalTwin
from src.analytics.evaluation import summarize
from src.utils.identity import stamp

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
def main():
    city=load_city(); oel=city['oel_instance']; ext=city['project_extension']; grid=city['grid']
    parcels=[Parcel(f'P{i+1}',tuple(stop),priority=(i%3)+1,window=(0,ext['horizon_slots'])) for i,stop in enumerate(oel['delivery_stops'])]
    vehicles=[Vehicle(f'V{i+1}',tuple(oel['start']),capacity=ext['vehicle_capacity'],capabilities=set(ext['vehicle_capabilities'][i])) for i in range(ext['fleet_size'])]
    schedule=FleetCSP(parcels,vehicles,list(range(ext['horizon_slots'])),lambda a,b:1,ext['charging_bays']).solve()
    risk=DelayRisk().fit(5000); queries=[risk.query({'weather':True,'rush_hour':True}),risk.query({'congestion':True}),risk.query({'weather':False,'rush_hour':True})]
    route=plan(oel['start'],oel['delivery_stops'],grid,oel['terrain_cost'],[q.probability for q in queries])
    twin=DigitalTwin(city); metrics=[twin.run_day(day,c) for day in range(10) for c in ('C0','C1','C2')]
    with (OUT/'metrics.csv').open('w',newline='',encoding='utf8') as f:
        fields=list(metrics[0].__dict__); w=csv.DictWriter(f,fields); w.writeheader(); w.writerows(x.__dict__ for x in metrics)
    result={'stamp':stamp(),'instance_id':oel['instance_id'],'members':MEMBERS,'oel':oel,'project_extension':ext,'schedule':{'feasible':schedule.feasible,'attempted':schedule.attempted,'backtracks':schedule.backtracks,'seconds':schedule.seconds,'violations':schedule.violations},'route':route.__dict__,'risk_queries':[q.__dict__ for q in queries],'summary':summarize(metrics)}
    (OUT/'official_results.json').write_text(json.dumps(result,indent=2,default=str),encoding='utf8')
    print(stamp()); print(json.dumps(result,indent=2,default=str)); return result
if __name__=='__main__': main()
