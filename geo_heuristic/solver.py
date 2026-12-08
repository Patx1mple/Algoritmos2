"""Enfoque 2: Heurística geométrica constructiva + mejora local 2-opt con control no-fly."""
import math
import time
from typing import Dict, List, Tuple
from common.model import ObjectiveVec, ProblemInstance, pareto_filter


def _polar_angle(cx: float, cy: float, x: float, y: float) -> float:
    return math.atan2(y - cy, x - cx)


def _two_opt(instance: ProblemInstance, route: List[int], risk_weight: float) -> List[int]:
    best = route[:]
    improved = True
    n = len(best)
    while improved:
        improved = False
        for i in range(1, n - 2):
            for j in range(i + 1, n - 1):
                candidate = best[:i] + best[i : j + 1][::-1] + best[j + 1 :]
                d_new, r_new, rec_new, feas_new = instance.evaluate_tour(candidate)
                d_old, r_old, rec_old, _ = instance.evaluate_tour(best)
                if feas_new and (
                    (d_new + risk_weight * r_new + 15.0 * rec_new)
                    < (d_old + risk_weight * r_old + 15.0 * rec_old)
                ):
                    best = candidate
                    improved = True
    return best


def solve_geo_heuristic(instance: ProblemInstance) -> Dict:
    """Genera rutas factibles rápidas ordenando destinos angularmente respecto al hub
    y aplicando búsqueda local 2-opt bajo distintos pesos distancia/riesgo.
    """
    t0 = time.perf_counter()
    hub = instance.hub_index
    hub_node = instance.nodes[hub]
    deliveries = instance.delivery_indices

    sorted_del = sorted(
        deliveries,
        key=lambda idx: _polar_angle(
            hub_node.x, hub_node.y, instance.nodes[idx].x, instance.nodes[idx].y
        ),
    )

    candidates: List[Tuple[List[int], ObjectiveVec]] = []
    for risk_w in [0.2, 0.6, 1.0, 1.8, 3.0]:
        base_tour = [hub] + sorted_del + [hub]
        refined = _two_opt(instance, base_tour, risk_weight=risk_w)
        d, r, rec, feas = instance.evaluate_tour(refined)
        if feas:
            candidates.append((refined, (d, r, float(rec))))

    pareto = pareto_filter(candidates)
    elapsed = time.perf_counter() - t0

    return {
        "algorithm": "geo_heuristic",
        "elapsed_sec": elapsed,
        "candidates_evaluated": len(candidates),
        "pareto_front": [
            {"route": r, "objectives": {"distance": o[0], "risk": o[1], "recharges": int(o[2])}}
            for r, o in pareto
        ],
    }