"""
Route Optimization using Dijkstra's Algorithm + Risk-weighted scoring
Simulates a road network and finds safest vs fastest routes
"""
import numpy as np
import heapq, random

random.seed(42)
np.random.seed(42)

# Simulated road network nodes (lat/lng approximate for Sri Lanka / generic city)
NODES = {
    "A": {"name": "Central Hub", "lat": 6.9271, "lng": 79.8612},
    "B": {"name": "North Gate", "lat": 6.9500, "lng": 79.8700},
    "C": {"name": "East Junction", "lat": 6.9271, "lng": 79.9000},
    "D": {"name": "South Terminal", "lat": 6.8800, "lng": 79.8612},
    "E": {"name": "West Cross", "lat": 6.9271, "lng": 79.8200},
    "F": {"name": "Airport Road", "lat": 7.0000, "lng": 79.8900},
    "G": {"name": "Market Square", "lat": 6.9100, "lng": 79.8750},
    "H": {"name": "University", "lat": 6.9400, "lng": 79.8550},
    "I": {"name": "Port Area", "lat": 6.9500, "lng": 79.8400},
    "J": {"name": "Suburb North", "lat": 7.0200, "lng": 79.8600},
}

# Edges: (from, to, distance_km, base_risk_factor, road_type)
EDGES = [
    ("A", "B", 5.0, 0.3, "Urban"),
    ("A", "C", 8.0, 0.4, "Urban"),
    ("A", "D", 6.0, 0.35, "Urban"),
    ("A", "E", 4.0, 0.25, "Urban"),
    ("A", "G", 3.0, 0.45, "Urban"),
    ("B", "F", 7.0, 0.2, "Highway"),
    ("B", "H", 4.0, 0.3, "Urban"),
    ("B", "I", 5.0, 0.35, "Urban"),
    ("C", "G", 4.0, 0.5, "Urban"),
    ("D", "G", 3.0, 0.4, "Urban"),
    ("E", "I", 5.0, 0.3, "Urban"),
    ("F", "J", 6.0, 0.15, "Highway"),
    ("H", "I", 3.0, 0.25, "Urban"),
    ("I", "J", 8.0, 0.2, "Highway"),
    ("G", "H", 4.0, 0.35, "Urban"),
]

def build_graph(weather="Clear", time_of_day="Morning", traffic=0.5):
    """Build adjacency graph with dynamic risk weights"""
    weather_mult = {"Clear": 1.0, "Cloudy": 1.1, "Rainy": 1.4, "Foggy": 1.6, "Stormy": 2.0}.get(weather, 1.0)
    time_mult = {"Morning": 1.1, "Afternoon": 1.0, "Evening": 1.2, "Night": 1.5}.get(time_of_day, 1.0)
    traffic_mult = 1 + traffic * 0.5

    graph = {n: [] for n in NODES}
    edge_info = []

    for u, v, dist, base_risk, rtype in EDGES:
        risk = min(base_risk * weather_mult * time_mult * traffic_mult, 1.0)
        # Add some randomness to simulate real conditions
        dist_var = dist * (1 + random.uniform(-0.05, 0.15))

        graph[u].append((v, dist_var, risk))
        graph[v].append((u, dist_var, risk))  # bidirectional

        edge_info.append({
            "from": u, "to": v,
            "distance": round(dist_var, 2),
            "risk": round(risk, 3),
            "road_type": rtype
        })

    return graph, edge_info


def dijkstra_risk(graph, start, end, weight="risk"):
    """Dijkstra's algorithm weighted by risk or distance"""
    heap = [(0, start, [start], 0)]  # (cost, node, path, total_dist)
    visited = set()

    while heap:
        cost, node, path, total_dist = heapq.heappop(heap)
        if node in visited:
            continue
        visited.add(node)
        if node == end:
            return path, round(cost, 4), round(total_dist, 2)
        for neighbor, dist, risk in graph[node]:
            if neighbor not in visited:
                edge_cost = risk if weight == "risk" else dist
                heapq.heappush(heap, (cost + edge_cost, neighbor, path + [neighbor], total_dist + dist))

    return [], float("inf"), float("inf")


def get_route_options(start="A", end="J", weather="Clear", time_of_day="Morning", traffic=0.5):
    """Return safest and fastest routes with comparison"""
    if start not in NODES or end not in NODES:
        start, end = "A", "J"

    graph, edge_info = build_graph(weather, time_of_day, traffic)

    safe_path, safe_risk, safe_dist = dijkstra_risk(graph, start, end, weight="risk")
    fast_path, fast_dist, fast_risk = dijkstra_risk(graph, start, end, weight="distance")

    def path_to_nodes(path):
        return [{"id": n, **NODES[n]} for n in path if n in NODES]

    return {
        "safest_route": {
            "path": safe_path,
            "nodes": path_to_nodes(safe_path),
            "total_risk_score": round(safe_risk, 3),
            "total_distance_km": round(safe_dist, 1),
            "estimated_time_min": round(safe_dist / 40 * 60, 0),
            "label": "Safest Route"
        },
        "fastest_route": {
            "path": fast_path,
            "nodes": path_to_nodes(fast_path),
            "total_risk_score": round(fast_risk, 3),
            "total_distance_km": round(fast_dist, 1),
            "estimated_time_min": round(fast_dist / 55 * 60, 0),
            "label": "Fastest Route"
        },
        "network_nodes": [{"id": k, **v} for k, v in NODES.items()],
        "network_edges": edge_info,
        "conditions": {
            "weather": weather,
            "time_of_day": time_of_day,
            "traffic_density": traffic
        }
    }
