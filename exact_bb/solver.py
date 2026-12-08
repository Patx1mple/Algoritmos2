"""Enfoque 1: Branch-and-Bound multiobjetivo con cota inferior y poda."""
import time
from typing import Dict, List, Tuple
from common.model import ObjectiveVec, ProblemInstance, pareto_filter


def _min_outgoing_edge(
    instance: ProblemInstance, node: int, allowed: List[int]
) -> Tuple[float, float]:
    best_d, best_r = 1e9, 1e9
    for nxt in allowed:
        if nxt == node:
            continue
        ec = instance.edges.get((node, nxt))
        if ec and ec.feasible:
            if ec.distance < best_d:
                best_d = ec.distance
            if ec.risk < best_r:
                best_r = ec.risk
    return (0.0 if best_d == 1e9 else best_d, 0.0 if best_r == 1e9 else best_r)


def solve_exact_bb(
    instance: ProblemInstance,
    time_limit_sec: float = 3.0,
) -> Dict:
    """Búsqueda exacta guiada por cotas inferiores en distancia y riesgo."""
    t0 = time.perf_counter()
    hub = instance.hub_index
    deliveries = instance.delivery_indices

    solutions: List[Tuple[List[int], ObjectiveVec]] = []
    pruned_count = 0
    visited_nodes = 0

    best_dist_bound = float("inf")
    best_risk_bound = float("inf")

    def lower_bound(
        current: int, remaining: List[int], acc_dist: float, acc_risk: float
    ) -> Tuple[float, float]:
        rem_d = 0.0
        rem_r = 0.0
        candidates = remaining + [hub]
        for nd in [current] + remaining:
            md, mr = _min_outgoing_edge(instance, nd, candidates)
            rem_d += md
            rem_r += mr
        return (acc_dist + rem_d, acc_risk + rem_r)

    def dfs(
        current: int,
        remaining: List[int],
        path: List[int],
        acc_dist: float,
        acc_risk: float,
        recharges: int,
        batt: float,
    ):
        nonlocal pruned_count, visited_nodes, best_dist_bound, best_risk_bound
        visited_nodes += 1

        if time.perf_counter() - t0 > time_limit_sec:
            return

        if not remaining:
            ec_back = instance.edges.get((current, hub))
            if not ec_back or not ec_back.feasible:
                pruned_count += 1
                return
            full_path = path + [hub]
            d, r, rec_eval, feas = instance.evaluate_tour(full_path)
            if feas:
                obj: ObjectiveVec = (d, r, float(rec_eval))
                solutions.append((full_path, obj))
                if d < best_dist_bound:
                    best_dist_bound = d
                if r < best_risk_bound:
                    best_risk_bound = r
            return

        lb_d, lb_r = lower_bound(current, remaining, acc_dist, acc_risk)
        if lb_d > best_dist_bound * 1.15 and lb_r > best_risk_bound * 1.15:
            pruned_count += 1
            return

        ordered_next = sorted(
            remaining,
            key=lambda nxt: (
                instance.edges[(current, nxt)].risk + 0.5 * instance.edges[(current, nxt)].distance
                if (current, nxt) in instance.edges
                else 1e9
            ),
        )

        for nxt in ordered_next:
            ec = instance.edges.get((current, nxt))
            if not ec or not ec.feasible:
                pruned_count += 1
                continue

            new_rec = recharges
            new_batt = batt
            if new_batt < ec.battery:
                new_rec += 1
                new_batt = instance.battery_capacity
            new_batt -= ec.battery
            if instance.nodes[nxt].kind == "recharge":
                new_rec += 1
                new_batt = instance.battery_capacity

            next_rem = [x for x in remaining if x != nxt]
            dfs(
                nxt,
                next_rem,
                path + [nxt],
                acc_dist + ec.distance,
                acc_risk + ec.risk,
                new_rec,
                new_batt,
            )

    dfs(hub, deliveries, [hub], 0.0, 0.0, 0, instance.battery_capacity)
    pareto = pareto_filter(solutions)
    elapsed = time.perf_counter() - t0

    return {
        "algorithm": "exact_bb",
        "elapsed_sec": elapsed,
        "visited_states": visited_nodes,
        "pruned_states": pruned_count,
        "pareto_front": [
            {"route": r, "objectives": {"distance": o[0], "risk": o[1], "recharges": int(o[2])}}
            for r, o in pareto
        ],
    }