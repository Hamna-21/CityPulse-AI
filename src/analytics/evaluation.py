import json, csv
from pathlib import Path
from statistics import mean, stdev

def ci95(values):
    if len(values)<2:return (mean(values),0.0)
    return mean(values),1.96*stdev(values)/(len(values)**.5)

def summarize(rows):
    out={}
    for config in sorted({r.configuration for r in rows}):
        group=[r for r in rows if r.configuration==config]
        m,e=ci95([r.on_time for r in group]); out[config]={'on_time_mean':m,'on_time_ci95':e,'route_cost_mean':mean([r.route_cost for r in group]),'interceptions':sum(r.interceptions for r in group)}
    return out
