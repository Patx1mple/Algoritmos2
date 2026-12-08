"""Punto de entrada principal para ejecutar los algoritmos sobre una instancia .json."""
import argparse
import json
from common.model import ProblemInstance
from exact_bb.solver import solve_exact_bb
from geo_heuristic.solver import solve_geo_heuristic
from metaheuristic.solver import solve_metaheuristic


def main():
    parser = argparse.ArgumentParser(description="Planificación multiobjetivo de rutas de drones")
    parser.add_argument("--instance", required=True, help="Ruta al archivo .json de instancia")
    parser.add_argument(
        "--algo",
        default="all",
        choices=["exact_bb", "geo_heuristic", "metaheuristic", "all"],
        help="Algoritmo a ejecutar",
    )
    parser.add_argument("--time-limit", type=float, default=3.0, help="Límite de tiempo para exact_bb (s)")
    parser.add_argument("--iterations", type=int, default=800, help="Iteraciones para metaheuristic")
    args = parser.parse_args()

    instance = ProblemInstance.from_json(args.instance)
    results = {}

    if args.algo in ("exact_bb", "all"):
        results["exact_bb"] = solve_exact_bb(instance, time_limit_sec=args.time_limit)
    if args.algo in ("geo_heuristic", "all"):
        results["geo_heuristic"] = solve_geo_heuristic(instance)
    if args.algo in ("metaheuristic", "all"):
        results["metaheuristic"] = solve_metaheuristic(instance, iterations=args.iterations)

    print(json.dumps({"instance": instance.name, "results": results}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()