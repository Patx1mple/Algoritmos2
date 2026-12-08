"""Enfoque 3: Metaheurística Simulated Annealing multi-dirección + selección de Pareto."""
import math
import random
import time
from typing import Dict, List, Tuple
from common.model import ObjectiveVec, ProblemInstance, pareto_filter


def _scalar_cost(obj: ObjectiveVec, alpha: float, beta: float) -> float:
    return alpha * obj[0] + beta * obj[1] + 20.0 * obj[2]


def solve_metaheuristic(
    instance: ProblemInstance,
    iterations: int = 800,
    seed: int = 42,
) -> Dict:
    """Simulated Annealing variando pesos (alpha, beta) para aproximar la frontera."""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    hub = instance.hub_index
    deliveries = instance.delivery_indices

    all_found: List[Tuple[List[int], ObjectiveVec]] = []
    weight_pairs = [(0.9, 0.1), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7), (0.1, 0.9)]
    iter_per_weight = max(100, iterations // len(weight_pairs))

    for alpha, beta in weight_pairs:
        perm = deliveries[:]
        rng.shuffle(perm)
        current_tour = [hub] + perm + [hub]
        d, r, rec, _ = instance.evaluate_tour(current_tour)
        current_obj: ObjectiveVec = (d, r, float(rec))
        current_cost = _scalar_cost(current_obj, alpha, beta)

        temp = 50.0
        cooling = 0.992

        for _ in range(iter_per_weight):
            neighbor_perm = current_tour[1:-1][:]
            if len(neighbor_perm) >= 2:
                i, j = rng.sample(range(len(neighbor_perm)), 2)
                if rng.random() < 0.5:
                    neighbor_perm[i], neighbor_perm[j] = neighbor_perm[j], neighbor_perm[i]
                else:
                    lo, hi = min(i, j), max(i, j)
                    neighbor_perm[lo : hi + 1] = reversed(neighbor_perm[lo : hi + 1])

            candidate_tour = [hub] + neighbor_perm + [hub]
            nd, nr, nrec, nfeas = instance.evaluate_tour(candidate_tour)
            if not nfeas:
                temp *= cooling
                continue

            cand_obj: ObjectiveVec = (nd, nr, float(nrec))
            cand_cost = _scalar_cost(cand_obj, alpha, beta)
            delta = cand_cost - current_cost

            if delta <= 0 or rng.random() < math.exp(-delta / max(temp, 1e-6)):
                current_tour = candidate_tour
                current_obj = cand_obj
                current_cost = cand_cost
                all_found.append((current_tour[:], current_obj))

            temp *= cooling

    pareto = pareto_filter(all_found)
    elapsed = time.perf_counter() - t0

    return {
        "algorithm": "metaheuristic",
        "elapsed_sec": elapsed,
        "iterations": iterations,
        "pareto_front": [
            {"route": r, "objectives": {"distance": o[0], "risk": o[1], "recharges": int(o[2])}}
            for r, o in pareto
        ],
    }