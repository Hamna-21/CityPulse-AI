"""SVG fleet map built from live CompanyDay snapshots."""
import html

import streamlit as st

from config import GRID, INSTANCE
from world.grid import TERRAIN_NAMES


VEHICLE_COLORS = {"V1": "#2563EB", "V2": "#7C3AED", "V3": "#059669"}
STATE_COLORS = {"pending": "#64748B", "in-transit": "#2563EB",
                "delivered": "#059669", "late": "#DC2626"}
TERRAIN_COLORS = {-1: "#CBD5E1", 0: "#FFFFFF", 1: "#E8F5E9",
                  2: "#F1E7D2", 3: "#DBEAFE"}


def fleet_svg(snapshot):
    """Create one visible label per parcel in the map's destination rail."""
    cell_size = 15
    grid_width = GRID.shape[1] * cell_size
    grid_height = GRID.shape[0] * cell_size
    rail_x = grid_width + 22
    width = rail_x + 340
    height = max(grid_height + 18, 590)

    def center(cell):
        return (cell[1] * cell_size + cell_size / 2,
                cell[0] * cell_size + cell_size / 2)

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" '
             'aria-label="Live city fleet map with three vehicles, parcel IDs, routes, rival and disruptions" '
             'style="width:100%;height:auto;background:#FFF7ED;border:1px solid #E5E7EB;border-radius:10px">']
    parts.append(f'<rect x="0" y="0" width="{grid_width}" height="{grid_height}" fill="#FFF7ED"/>')
    for row in range(GRID.shape[0]):
        for col in range(GRID.shape[1]):
            code = int(GRID[row, col])
            terrain = TERRAIN_NAMES.get(code, "blocked")
            cost = INSTANCE["terrain_cost"].get(terrain)
            tooltip = f"Grid cell ({row}, {col}); {terrain}; entry cost {cost if cost is not None else 'unavailable'}"
            risk = snapshot.get("risk_cells", {}).get((row, col))
            if risk is not None:
                if risk["delay_probability"] is not None:
                    tooltip += (f"; P(delay) {risk['delay_probability']:.3f}; "
                                f"risk-adjusted entry cost {risk['adjusted_cost']:.3f}")
                else:
                    tooltip += f"; ordinary route entry cost {risk['adjusted_cost']:.3f}"
            parts.append(f'<rect x="{col * cell_size}" y="{row * cell_size}" '
                         f'width="{cell_size - 1}" height="{cell_size - 1}" '
                         f'fill="{TERRAIN_COLORS.get(code, "#FFFFFF")}">'
                         f'<title>{html.escape(tooltip)}</title></rect>')

    def route(cells, color, dashed=False, opacity=1, width_px=3):
        if len(cells) < 2:
            return
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in map(center, cells))
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" '
                     f'stroke-width="{width_px}" stroke-linejoin="round" '
                     f'opacity="{opacity}"{dash}/>')

    for vehicle in snapshot["vehicles"]:
        color = VEHICLE_COLORS[vehicle["id"]]
        route(vehicle["planned_route"], color, dashed=True, opacity=0.75, width_px=3)
        route(vehicle["actual_route"], color, opacity=0.9, width_px=2)
    route(snapshot["rival_path"][-120:], "#DC2626", opacity=0.7, width_px=2)

    dx, dy = center(snapshot["depot"])
    parts.append(f'<rect x="{dx-6:.1f}" y="{dy-6:.1f}" width="12" height="12" '
                 'fill="#F97316" stroke="#9A3412" stroke-width="2"><title>Depot</title></rect>')
    grouped = {}
    for parcel in snapshot["parcels"]:
        grouped.setdefault(parcel["destination"], []).append(parcel)
    for destination, parcels in sorted(grouped.items()):
        x, y = center(destination)
        tooltip = html.escape(", ".join(f"{p['id']} {p['state']}" for p in parcels))
        parts.append(f'<g><title>{tooltip}</title><circle cx="{x:.1f}" cy="{y:.1f}" r="9" '
                     'fill="#FFFFFF" stroke="#F97316" stroke-width="3"/>'
                     f'<text x="{x:.1f}" y="{y+3:.1f}" text-anchor="middle" '
                     f'font-size="9" font-weight="700" fill="#1F2937">{len(parcels)}</text></g>')
    colocated = {}
    for vehicle in snapshot["vehicles"]:
        colocated.setdefault(vehicle["position"], []).append(vehicle)
    offsets = [(-7, -7), (8, -7), (0, 9)]
    for position, vehicles in colocated.items():
        x, y = center(position)
        for index, vehicle in enumerate(vehicles):
            ox, oy = offsets[index % len(offsets)]
            vx, vy = x + ox, y + oy
            vid = vehicle["id"]
            parts.append(f'<g><title>{vid} at {position}; load {len(vehicle["load"])} '
                         f'of {vehicle["capacity"]}</title>'
                         f'<circle cx="{vx:.1f}" cy="{vy:.1f}" r="8" '
                         f'fill="{VEHICLE_COLORS[vid]}" stroke="#FFFFFF" stroke-width="2"/>'
                         f'<text x="{vx+10:.1f}" y="{vy+3:.1f}" font-size="10" '
                         f'font-weight="800" fill="{VEHICLE_COLORS[vid]}">{vid}</text></g>')
    rx, ry = center(snapshot["rival"])
    parts.append(f'<g><title>Chaser rival at {snapshot["rival"]}</title>'
                 f'<polygon points="{rx:.1f},{ry-8:.1f} {rx+8:.1f},{ry:.1f} '
                 f'{rx:.1f},{ry+8:.1f} {rx-8:.1f},{ry:.1f}" '
                 'fill="#DC2626" stroke="#FFFFFF" stroke-width="2"/></g>')

    parts.append(f'<rect x="{rail_x-8}" y="8" width="332" height="{height-16}" '
                 'rx="10" fill="#FFFFFF" stroke="#E5E7EB"/>')
    parts.append(f'<text x="{rail_x+6}" y="31" font-size="16" font-weight="800" '
                 'fill="#1F2937">Parcel destinations</text>')
    parts.append(f'<text x="{rail_x+6}" y="49" font-size="11" fill="#64748B">'
                 f'{len(snapshot["parcels"])} parcel IDs at {len(grouped)} city stops</text>')
    top = 72
    for destination, parcels in sorted(grouped.items()):
        heading = f"Stop {destination[0]}, {destination[1]}  |  {len(parcels)} parcels"
        parts.append(f'<text x="{rail_x+6}" y="{top}" font-size="12" font-weight="700" '
                     f'fill="#EA580C">{html.escape(heading)}</text>')
        for index, parcel in enumerate(sorted(parcels, key=lambda p: p["id"])):
            column = index % 3
            row = index // 3
            x = rail_x + 6 + column * 106
            y = top + 19 + row * 17
            color = STATE_COLORS[parcel["state"]]
            label = f"{parcel['id']} {parcel['vehicle'] or 'NA'}"
            title = (f"{parcel['id']} {parcel['state']}; vehicle {parcel['vehicle']}; "
                     f"deadline slot {parcel['deadline']}; destination {destination}")
            parts.append(f'<g><title>{html.escape(title)}</title>'
                         f'<circle cx="{x+3}" cy="{y-3}" r="3" fill="{color}"/>'
                         f'<text x="{x+10}" y="{y}" font-size="10" fill="#1F2937">'
                         f'{html.escape(label)}</text></g>')
        top += 34 + ((len(parcels) + 2) // 3) * 17
    parts.append('</svg>')
    return "".join(parts)


def draw_fleet_map(snapshot):
    st.iframe(fleet_svg(snapshot), height=850,
              alt="Live city grid with vehicle routes, parcel destinations and rival movement")
    st.caption("V1 blue, V2 purple, V3 green. Solid lines show actual travel; dashed lines show planned routes. "
               "Orange marks the depot and parcel stops. Red marks the chaser and late parcels. "
               "Hover over a marker or parcel ID for details.")
