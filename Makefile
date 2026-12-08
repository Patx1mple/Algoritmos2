INSTANCE ?= data/instance_n10.json
ALGO ?= all

.PHONY: help run generate benchmark clean

help:
	@echo "Comandos disponibles:"
	@echo "  make generate                        -> Genera instancias JSON (N=10, 15, 20, 25)"
	@echo "  make run INSTANCE=... ALGO=...       -> Ejecuta algoritmos (exact_bb | geo_heuristic | metaheuristic | all)"
	@echo "  make benchmark                       -> Ejecuta 5 replicas y genera CSV, JSON y graficas PNG"
	@echo "  make clean                           -> Limpia archivos temporales"

generate:
	python common/generator.py --out-dir data

run:
	python main.py --instance $(INSTANCE) --algo $(ALGO)

benchmark:
	python benchmark.py

clean:
	python -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"