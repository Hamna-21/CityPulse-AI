from pydantic import BaseModel, Field

class RouteRequest(BaseModel): vehicle_id: str; stop_ids: list[str]=Field(min_length=1)
class RiskRequest(BaseModel): corridor: str; weather: str='current'; rush_hour: bool=False
class SimulationRequest(BaseModel): weather: str='clear'; rush_hour: bool=False; days: int=1
class RescheduleRequest(BaseModel): affected_parcel_ids: list[str]=Field(min_length=1)

TOOLS={'plan_route':RouteRequest,'query_risk':RiskRequest,'simulate':SimulationRequest,'reschedule':RescheduleRequest}

def validate_tool_call(name, arguments):
    if name not in TOOLS:return {'valid':False,'error':f'Unsupported tool: {name}'}
    try:return {'valid':True,'arguments':TOOLS[name].model_validate(arguments).model_dump()}
    except Exception as exc:return {'valid':False,'error':str(exc)}
