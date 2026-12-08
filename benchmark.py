"""Script de experimentación: 5 réplicas, memoria pico, hipervolumen, diversidad y gráficas."""
import csv
import json
import math
import os
import statistics
import time
import tracemalloc
from typing import Dict, List, Tuple

from common.model import ProblemInstance
from exact_bb.solver import solve_exact_bb
from geo_heuristic.solver import solve_geo_heuristic
from metaheuristic.solver import solve_metaheuristic


def compute_hypervolume_2d(
    front: List[Tuple[float, float]], ref_point: Tuple[float, float]
) -> float:
    """Hipervolumen dominado en 2D (distancia, riesgo) respecto a un punto de referencia peor."""
    valid = [p for p in front if p[0] < ref_point[0] and p[1] < ref_point[1]]
    if not valid:
        return 0.0
    valid.sort(key=lambda p: p[0])
    hv = 0.0
    prev_y = ref_point[1]
    for x, y in valid:
        if y < prev_y:
            hv += (ref_point[0] - x) * (prev_y - y)
            prev_y = y
    return hv


def compute_pareto_diversity(front: List[Tuple[float, float]]) -> float:
    """Diversidad de la frontera: distancia euclídea media entre soluciones consecutivas ordenadas."""
    if len(front) < 2:
        return 0.0
    pts = sorted(set(front), key=lambda p: (p[0], p[1]))
    if len(pts) < 2:
        return 0.0
    dists = [
        math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        for i in range(len(pts) - 1)
    ]
    return statistics.mean(dists)


def run_single_trial(
    algo: str, instance: ProblemInstance, replica_seed: int, bb_time_limit: float = 2.5
) -> Tuple[float, float, List[Tuple[float, float, int]]]:
    """Ejecuta una réplica midiendo tiempo (s), memoria pico (KB) y frontera obtenida."""
    tracemalloc.start()
    t0 = time.perf_counter()

    if algo == "exact_bb":
        res = solve_exact_bb(instance, time_limit_sec=bb_time_limit)
    elif algo == "geo_heuristic":
        res = solve_geo_heuristic(instance)
    elif algo == "metaheuristic":
        res = solve_metaheuristic(instance, iterations=800, seed=replica_seed)
    else:
        raise ValueError(f"Algoritmo desconocido: {algo}")

    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    front = [
        (
            item["objectives"]["distance"],
            item["objectives"]["risk"],
            item["objectives"]["recharges"],
        )
        for item in res["pareto_front"]
    ]
    return elapsed, peak_bytes / 1024.0, front


def main():
    sizes = [10, 15, 20, 25]
    algos = ["exact_bb", "geo_heuristic", "metaheuristic"]
    replicas = 5
    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)

    summary_rows: List[Dict] = []

    for n in sizes:
        inst_path = os.path.join("data", f"instance_n{n}.json")
        if not os.path.exists(inst_path):
            raise FileNotFoundError(
                f"No existe {inst_path}. Ejecuta primero: make generate"
            )
        instance = ProblemInstance.from_json(inst_path)

        raw_trials: Dict[str, List[Tuple[float, float, List[Tuple[float, float, int]]]]] = {
            a: [] for a in algos
        }
        all_2d_points: List[Tuple[float, float]] = []

        for algo in algos:
            for rep in range(replicas):
                elapsed, peak_kb, front = run_single_trial(
                    algo, instance, replica_seed=1000 + rep * 37
                )
                raw_trials[algo].append((elapsed, peak_kb, front))
                all_2d_points.extend((p[0], p[1]) for p in front)

        if all_2d_points:
            ref_d = max(p[0] for p in all_2d_points) * 1.2
            ref_r = max(p[1] for p in all_2d_points) * 1.2
        else:
            ref_d, ref_r = 2000.0, 3000.0

        for algo in algos:
            times = [t[0] for t in raw_trials[algo]]
            mems = [t[1] for t in raw_trials[algo]]
            hvs = []
            divs = []
            front_sizes = []
            avg_recharges = []

            for _, _, front in raw_trials[algo]:
                pts_2d = [(p[0], p[1]) for p in front]
                hvs.append(compute_hypervolume_2d(pts_2d, (ref_d, ref_r)))
                divs.append(compute_pareto_diversity(pts_2d))
                front_sizes.append(len(front))
                if front:
                    avg_recharges.append(statistics.mean(p[2] for p in front))

            summary_rows.append(
                {
                    "N": n,
                    "algorithm": algo,
                    "time_mean_sec": round(statistics.mean(times), 6),
                    "time_std_sec": round(statistics.pstdev(times), 6),
                    "peak_mem_kb_mean": round(statistics.mean(mems), 2),
                    "hypervolume_mean": round(statistics.mean(hvs), 2),
                    "diversity_mean": round(statistics.mean(divs), 2),
                    "pareto_size_mean": round(statistics.mean(front_sizes), 2),
                    "recharges_mean": round(statistics.mean(avg_recharges), 2)
                    if avg_recharges
                    else 0.0,
                }
            )

    csv_path = os.path.join(out_dir, "benchmark_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = os.path.join(out_dir, "benchmark_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2, ensure_ascii=False)

    print(f"Resultados guardados en {csv_path} y {json_path}")

    try:
        import matplotlib.pyplot as plt

        labels = {
            "exact_bb": "Exact Branch & Bound",
            "geo_heuristic": "Heurística Geométrica + 2-opt",
            "metaheuristic": "Metaheurística (SA Multi-dirección)",
        }

        # 1. Tiempo vs N (escala logarítmica)
        plt.figure(figsize=(8, 5))
        for algo in algos:
            xs = [r["N"] for r in summary_rows if r["algorithm"] == algo]
            ys = [max(r["time_mean_sec"], 1e-6) for r in summary_rows if r["algorithm"] == algo]
            plt.plot(xs, ys, marker="o", linewidth=2, label=labels[algo])
        plt.yscale("log")
        plt.xlabel("Número de destinos (N)")
        plt.ylabel("Tiempo medio (s) [escala log]")
        plt.title("Tiempo de ejecución medio vs. N (5 réplicas)")
        plt.xticks(sizes)
        plt.grid(True, which="both", linestyle="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "tiempo_vs_n_log.png"), dpi=160)
        plt.close()

        # 2. Hipervolumen dominado por técnica
        plt.figure(figsize=(8, 5))
        for algo in algos:
            xs = [r["N"] for r in summary_rows if r["algorithm"] == algo]
            ys = [r["hypervolume_mean"] for r in summary_rows if r["algorithm"] == algo]
            plt.plot(xs, ys, marker="s", linewidth=2, label=labels[algo])
        plt.xlabel("Número de destinos (N)")
        plt.ylabel("Hipervolumen dominado medio")
        plt.title("Hipervolumen dominado de la frontera de Pareto vs. N")
        plt.xticks(sizes)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "hipervolumen_vs_n.png"), dpi=160)
        plt.close()

        # 3. Diversidad de la frontera (distancia media entre soluciones)
        plt.figure(figsize=(8, 5))
        for algo in algos:
            xs = [r["N"] for r in summary_rows if r["algorithm"] == algo]
            ys = [r["diversity_mean"] for r in summary_rows if r["algorithm"] == algo]
            plt.plot(xs, ys, marker="^", linewidth=2, label=labels[algo])
        plt.xlabel("Número de destinos (N)")
        plt.ylabel("Distancia media entre soluciones no dominadas")
        plt.title("Diversidad de la frontera de Pareto vs. N")
        plt.xticks(sizes)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "diversidad_vs_n.png"), dpi=160)
        plt.close()

        print(f"Gráficas guardadas en {out_dir}/ (*.png)")
    except ImportError:
        print("Aviso: matplotlib no está instalado. Instala con 'pip install matplotlib' para generar los PNG.")


if __name__ == "__main__":
    main()