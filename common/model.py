"""Modelado formal del problema multiobjetivo de rutas de drones con rodeo de zonas no-fly."""
from dataclasses import dataclass, field
import heapq
import json
import math
from typing import Dict, List, Tuple
from common.geometry import Point, Polygon, point_in_polygon, segment_hits_nofly


@dataclass
class Node:
    id: int
    x: float
    y: float
    kind: str  # "hub", "delivery", "recharge"
    risk_factor: float = 1.0

    @property
    def pos(self) -> Point:
        return (self.x, self.y)


@dataclass
class EdgeCost:
    distance: float
    risk: float
    battery: float
    feasible: bool = True


@dataclass
class ProblemInstance:
    name: str
    nodes: List[Node]
    no_fly_zones: List[Polygon]
    battery_capacity: float = 140.0
    nofly_penalty: float = 1e6
    edges: Dict[Tuple[int, int], EdgeCost] = field(default_factory=dict)

    def __post_init__(self):
        if not self.edges:
            self._build_graph()

    def _waypoint_pool(self) -> List[Point]:
        """Genera waypoints seguros expandidos ligeramente desde cada polígono no-fly."""
        waypoints: List[Point] = []
        for poly in self.no_fly_zones:
            cx = sum(p[0] for p in poly) / len(poly)
            cy = sum(p[1] for p in poly) / len(poly)
            for vx, vy in poly:
                dx, dy = vx - cx, vy - cy
                length = math.hypot(dx, dy) or 1.0
                wp = (vx + 2.2 * dx / length, vy + 2.2 * dy / length)
                if not any(point_in_polygon(wp, z) for z in self.no_fly_zones):
                    waypoints.append(wp)
        return waypoints

    def _shortest_safe_path(
        self, start: Point, goal: Point, waypoints: List[Point]
    ) -> Tuple[float, bool]:
        """Calcula la distancia sin cruzar zonas no-fly (directa o rodeando por waypoints)."""
        if not segment_hits_nofly(start, goal, self.no_fly_zones):
            return (math.hypot(start[0] - goal[0], start[1] - goal[1]), True)

        pts = [start, goal] + waypoints
        m = len(pts)
        adj: List[List[Tuple[int, float]]] = [[] for _ in range(m)]
        for i in range(m):
            for j in range(i + 1, m):
                if not segment_hits_nofly(pts[i], pts[j], self.no_fly_zones):
                    d = math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
                    adj[i].append((j, d))
                    adj[j].append((i, d))

        dist = [float("inf")] * m
        dist[0] = 0.0
        pq: List[Tuple[float, int]] = [(0.0, 0)]
        while pq:
            cur_d, u = heapq.heappop(pq)
            if cur_d > dist[u]:
                continue
            if u == 1:
                return (cur_d, True)
            for v, w in adj[u]:
                if cur_d + w < dist[v]:
                    dist[v] = cur_d + w
                    heapq.heappush(pq, (dist[v], v))

        return (math.hypot(start[0] - goal[0], start[1] - goal[1]) + self.nofly_penalty, False)

    def _build_graph(self):
        n = len(self.nodes)
        waypoints = self._waypoint_pool()
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                u, v = self.nodes[i], self.nodes[j]
                dist, feasible = self._shortest_safe_path(u.pos, v.pos, waypoints)
                avg_risk = 0.5 * (u.risk_factor + v.risk_factor)
                risk = dist * avg_risk + (self.nofly_penalty if not feasible else 0.0)
                battery = dist * 1.15
                self.edges[(i, j)] = EdgeCost(
                    distance=dist,
                    risk=risk,
                    battery=battery,
                    feasible=feasible,
                )

    @property
    def delivery_indices(self) -> List[int]:
        return [nd.id for nd in self.nodes if nd.kind == "delivery"]

    @property
    def hub_index(self) -> int:
        for nd in self.nodes:
            if nd.kind == "hub":
                return nd.id
        return 0

    def evaluate_tour(self, tour: List[int]) -> Tuple[float, float, int, bool]:
        """Evalúa una ruta cerrada [hub, ..., hub].
        Devuelve: (distancia_total, riesgo_total, num_recargas, es_factible).
        """
        if len(tour) < 2:
            return (1e9, 1e9, 999, False)

        total_dist = 0.0
        total_risk = 0.0
        recharges = 0
        current_battery = self.battery_capacity
        feasible = True

        for idx in range(len(tour) - 1):
            u, v = tour[idx], tour[idx + 1]
            ec = self.edges.get((u, v))
            if ec is None or not ec.feasible:
                feasible = False
                total_dist += self.nofly_penalty
                total_risk += self.nofly_penalty
                continue

            if current_battery < ec.battery:
                recharges += 1
                current_battery = self.battery_capacity

            current_battery -= ec.battery
            total_dist += ec.distance
            total_risk += ec.risk

            if self.nodes[v].kind == "recharge" and v != self.hub_index:
                recharges += 1
                current_battery = self.battery_capacity

        return (total_dist, total_risk, recharges, feasible)

    @classmethod
    def from_json(cls, path: str) -> "ProblemInstance":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        nodes = [
            Node(
                id=item["id"],
                x=float(item["x"]),
                y=float(item["y"]),
                kind=item.get("kind", "delivery"),
                risk_factor=float(item.get("risk_factor", 1.0)),
            )
            for item in data["nodes"]
        ]
        zones = [
            [(float(pt[0]), float(pt[1])) for pt in poly]
            for poly in data.get("no_fly_zones", [])
        ]
        return cls(
            name=data.get("name", path),
            nodes=nodes,
            no_fly_zones=zones,
            battery_capacity=float(data.get("battery_capacity", 140.0)),
        )


ObjectiveVec = Tuple[float, float, float]  # (distancia, riesgo, recargas)


def dominates(a: ObjectiveVec, b: ObjectiveVec) -> bool:
    """Minimización: a domina a b si <= en todo y < en al menos un objetivo."""
    not_worse = all(x <= y + 1e-9 for x, y in zip(a, b))
    strictly_better = any(x < y - 1e-9 for x, y in zip(a, b))
    return not_worse and strictly_better


def pareto_filter(
    candidates: List[Tuple[List[int], ObjectiveVec]]
) -> List[Tuple[List[int], ObjectiveVec]]:
    """Filtra el conjunto no dominado (Frontera de Pareto aproximada)."""
    front: List[Tuple[List[int], ObjectiveVec]] = []
    for route, obj in candidates:
        if any(dominates(other_obj, obj) for _, other_obj in candidates if other_obj is not obj):
            continue
        if not any(existing_obj == obj for _, existing_obj in front):
            front.append((route, obj))
    return front