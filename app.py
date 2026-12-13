import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import streamlit as st
from src.core.instance import load_city
from src.utils.identity import stamp
from src.risk.bayesian import DelayRisk

st.set_page_config(page_title='CityPulse AI',layout='wide')
city=load_city(); oel=city['oel_instance']; ext=city['project_extension']
st.sidebar.title('CityPulse AI'); page=st.sidebar.radio('Control tower',['Operations Overview','Live City Digital Twin','Risk Intelligence','AI Dispatcher','System Information'])
st.caption(stamp())
if page=='Operations Overview':
    st.title('CityPulse AI — Operations Overview'); a,b,c,d=st.columns(4); a.metric('Fleet',ext['fleet_size']); b.metric('Stops',len(oel['delivery_stops'])); c.metric('Rival',oel['adversary'].title()); d.metric('Instance',oel['instance_id'])
    st.info('Official state is loaded from the CMS-seeded OEL instance. Run run_all.py to generate experiment evidence.')
    st.write('Active twists:',', '.join(oel['twists']))
elif page=='Live City Digital Twin':
    st.title('Live City Digital Twin'); st.dataframe({'stop_id':[f'S{i+1}' for i in range(len(oel['delivery_stops']))],'row':[x[0] for x in oel['delivery_stops']],'column':[x[1] for x in oel['delivery_stops']]},use_container_width=True); st.write('Depot:',oel['start'],'Terrain costs:',oel['terrain_cost'])
elif page=='Risk Intelligence':
    st.title('Risk Intelligence'); model=DelayRisk().fit(5000); evidence={'weather':st.checkbox('Rainy weather'),'rush_hour':st.checkbox('Rush hour')}; st.metric('Estimated delay probability',f'{model.exact(evidence):.1%}'); st.caption('Probability is estimated from the project simulator and evidence shown above.')
elif page=='AI Dispatcher':
    st.title('AI Dispatcher'); st.write('Validated tools: plan_route, simulate, reschedule, query_risk.'); st.warning('Configure GOOGLE_API_KEY for live structured LLM calls; no-key mode does not claim to be an LLM evaluation.')
else:
    st.title('System Information'); st.json({'instance_id':oel['instance_id'],'members':stamp(),'grid_size':oel['grid_size'],'project_extension':ext})
