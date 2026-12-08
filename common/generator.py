"""Generador de instancias JSON reproducibles (N=10, 15, 20, 25) con zonas no-fly."""
import argparse
import json
import math
import os
import random
from typing import List, Tuple

Point = Tuple[float, float]
Polygon = List[Point]


def _point_in_polygon(pt: Point, poly: Polygon) -> bool:
    """Ray-casting para evitar colocar nodos dentro de una zona no-fly."""
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_inters = x1 + (y - y1) * (x2 - x1) / (y2 - y1 + 1e-15)
            if x < x_inters:
                inside = not inside
    return inside


def _is_safe_point(pt: Point, zones: List[Polygon], margin: float = 2.5) -> bool:
    """Verifica que pt no esté dentro ni demasiado pegado a ninguna zona no-fly."""
    for poly in zones:
        if _point_in_polygon(pt, poly):
            return False
        for i in range(len(poly)):
            a = poly[i]
            b = poly[(i + 1) % len(poly)]
            abx, aby = b[0] - a[0], b[1] - a[1]
            denom = abx * abx + aby * aby
            t = (
                0.0
                if denom == 0
                else max(0.0, min(1.0, ((pt[0] - a[0]) * abx + (pt[1] - a[1]) * aby) / denom))
            )
            proj_x = a[0] + t * abx
            proj_y = a[1] + t * aby
            if math.hypot(pt[0] - proj_x, pt[1] - proj_y) < margin:
                return False
    return True


def generate_instance(n_deliveries: int, seed: int) -> dict:
    rng = random.Random(seed)
    no_fly_zones: List[Polygon] = [
        [(30.0, 28.0), (41.0, 28.0), (41.0, 39.0), (30.0, 39.0)],
        [(59.0, 26.0), (71.0, 26.0), (68.0, 38.0), (57.0, 37.0)],
        [(32.0, 61.0), (44.0, 62.0), (42.0, 74.0), (31.0, 72.0)],
        [(60.0, 59.0), (72.0, 60.0), (70.0, 72.0), (59.0, 70.0)],
    ]

    nodes = [{"id": 0, "x": 50.0, "y": 50.0, "kind": "hub", "risk_factor": 0.5}]
    node_id = 1

    # Estaciones de recarga en zonas seguras
    for rx, ry in [(15.0, 15.0), (85.0, 85.0), (15.0, 85.0), (85.0, 15.0)]:
        cand = (rx + rng.uniform(-3.0, 3.0), ry + rng.uniform(-3.0, 3.0))
        while not _is_safe_point(cand, no_fly_zones, margin=2.0):
            cand = (rng.uniform(5.0, 95.0), rng.uniform(5.0, 95.0))
        nodes.append({
            "id": node_id,
            "x": round(cand[0], 2),
            "y": round(cand[1], 2),
            "kind": "recharge",
            "risk_factor": round(rng.uniform(0.6, 1.2), 2),
        })
        node_id += 1

    # Destinos de entrega garantizando distancia mínima a polígonos no-fly
    for _ in range(n_deliveries):
        while True:
            cand = (rng.uniform(5.0, 95.0), rng.uniform(5.0, 95.0))
            if _is_safe_point(cand, no_fly_zones, margin=2.5):
                break
        nodes.append({
            "id": node_id,
            "x": round(cand[0], 2),
            "y": round(cand[1], 2),
            "kind": "delivery",
            "risk_factor": round(rng.uniform(0.5, 3.0), 2),
        })
        node_id += 1

    return {
        "name": f"city_n{n_deliveries}_seed{seed}",
        "battery_capacity": 140.0,
        "nodes": nodes,
        "no_fly_zones": [[[p[0], p[1]] for p in poly] for poly in no_fly_zones],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for idx, n in enumerate([10, 15, 20, 25], start=1):
        inst = generate_instance(n, seed=100 * idx + n)
        out_path = os.path.join(args.out_dir, f"instance_n{n}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(inst, f, indent=2)
        print(f"Generada {out_path} ({len(inst['nodes'])} nodos, {len(inst['no_fly_zones'])} zonas no-fly)")


if __name__ == "__main__":
    main()