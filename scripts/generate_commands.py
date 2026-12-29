"""Print one training command per line for the full experiment grid.

    python scripts/generate_commands.py > experiment_list.txt
"""
from itertools import product

ENVS = ["walker-walk", "cheetah-run", "quadruped-run", "humanoid-run"]
UPDATE_RATIOS = [16, 32, 64]
METHODS = ["baseline", "resets", "spectral"]

if __name__ == "__main__":
    for env, ratio, method in product(ENVS, UPDATE_RATIOS, METHODS):
        print(f"bash scripts/run_experiment.sh {method} {env} {ratio}")
