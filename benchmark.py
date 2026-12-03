"""Offline benchmark (no API key needed) producing the numbers for the paper's results section."""
from __future__ import annotations

import numpy as np
import pandas as pd

from quantum_optimizer import Weights, build_problem, run_all
from resources import TASK_TYPES, SubTask


def random_tasks(rng: np.random.Generator, n: int) -> list[SubTask]:
    tasks = []
    for i in range(n):
        ttype = str(rng.choice(TASK_TYPES))
        expr = "12*7+3" if ttype == "math" and rng.random() < 0.3 else None
        tasks.append(SubTask(i + 1, f"task {i+1}", ttype, int(rng.integers(1, 6)), expr))
    return tasks


def run_benchmark(trials=20, n_tasks=4, budget_range=(4, 13), layers=2, seed=0,
                  weights: Weights | None = None, progress=None, backend="aer", noise=0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(trials):
        tasks = random_tasks(rng, n_tasks)
        budget = int(rng.integers(budget_range[0], budget_range[1] + 1))
        p = build_problem(tasks, budget, weights)
        res = run_all(p, layers=layers, seed=seed + t, backend=backend, noise=noise)
        opt = res["exact"].objective
        for k, r in res.items():
            rows.append({"trial": t, "solver": r.name, "qubits": p.n_qubits, "budget": p.budget,
                         "objective": r.objective, "approx_ratio": opt / r.objective if r.objective > 0 else 1.0,
                         "optimal": abs(r.objective - opt) < 1e-9, "feasible": r.feasible,
                         "runtime_s": r.runtime, "mean_quality": r.mean_quality, "cost": r.cost})
        if progress:
            progress((t + 1) / trials)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("solver").agg(
        mean_approx_ratio=("approx_ratio", "mean"), optimal_rate=("optimal", "mean"),
        feasible_rate=("feasible", "mean"), mean_quality=("mean_quality", "mean"),
        mean_cost=("cost", "mean"), mean_runtime_s=("runtime_s", "mean"), mean_qubits=("qubits", "mean"))
    return g.round(4).reset_index()


if __name__ == "__main__":
    out = run_benchmark(trials=20)
    print(summarise(out).to_string(index=False))
    out.to_csv("benchmark_results.csv", index=False)
