"""Measure each disruption against a matched day without that event."""
from project.simulation import CompanyDay


def measure_impacts(extension, parcels, assignment, seed, risk_multiplier=None):
    full = CompanyDay(extension, parcels, assignment, seed=seed,
                      risk_multiplier=risk_multiplier)
    full_result = full.run()
    if not full_result["validated"]:
        raise RuntimeError(f"Full day event validation failed: {full_result['violations'][:5]}")
    rows = []
    for event in extension["disruptions"]:
        without = {**extension,
                   "disruptions": [e for e in extension["disruptions"] if e is not event]}
        alternate = CompanyDay(without, parcels, assignment, seed=seed,
                               risk_multiplier=risk_multiplier)
        alternate_result = alternate.run()
        if not alternate_result["validated"]:
            raise RuntimeError(f"Counterfactual event validation failed: {alternate_result['violations'][:5]}")
        common = set(full.arrivals) & set(alternate.arrivals)
        late_full = sum(slot > full.parcels[pid].latest for pid, slot in full.arrivals.items())
        late_without = sum(slot > alternate.parcels[pid].latest
                           for pid, slot in alternate.arrivals.items())
        record = next(e for e in full.events if e["kind"] == "disruption"
                      and e["event"] == event["type"] and e["slot"] == event["slot"])
        rows.append({"event": event["type"], "slot": event["slot"],
                     "target": event["target"],
                     "affected_vehicles": str(record["affected_vehicles"]),
                     "affected_parcels": str(record["affected_parcels"]),
                     "recovery_valid": record["recovery"]["valid"],
                     "full_day_cost": full_result["executed_cost"],
                     "without_event_cost": alternate_result["executed_cost"],
                     "additional_cost": full_result["executed_cost"] -
                     alternate_result["executed_cost"],
                     "full_day_delivered": full_result["delivered"],
                     "without_event_delivered": alternate_result["delivered"],
                     "additional_parcels": len(full.parcels) - len(alternate.parcels),
                     "additional_late": late_full - late_without,
                     "extra_arrival_delay_slots": sum(
                         max(0, full.arrivals[pid] - alternate.arrivals[pid])
                         for pid in common),
                     "matched_parcels": len(common),
                     "full_validated": full_result["validated"],
                     "without_validated": alternate_result["validated"]})
    return rows
