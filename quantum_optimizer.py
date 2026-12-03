"""
QUBO formulation + solvers for the agent's orchestration problem.

Problem: assign each sub-task i to exactly one resource j (LLM tier or tool) to minimise
    sum_ij x_ij * (w_q*(1-quality_ij) + w_l*latency_ij + w_c*cost_ij)
subject to a GLOBAL cost budget  sum_ij cost_ij * x_ij <= B   (couples the sub-tasks,
so the problem is a Generalised-Assignment / knapsack-type NP-hard problem).

QUBO:  H = H_obj + lam_A * sum_i (sum_j x_ij - 1)^2 + lam_B * (sum cost*x + sum_k 2^k s_k - B)^2
where s_k are binary slack variables that turn the budget inequality into an equality.

QAOA is simulated exactly with a NumPy statevector (no quantum SDK required), so the
whole project runs on any laptop. The ansatz is a Quantum Alternating Operator Ansatz
(Hadfield et al., 2019): W-state initialisation per sub-task group and an XY ring mixer,
so every sampled state already satisfies the one-hot assignment constraint. The same QUBO
(Q, offset) can be exported to Qiskit/PennyLane.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

import config
from resources import MAX_COST, MAX_LAT, RESOURCES, SubTask, eligible, quality


@dataclass
class Weights:
    w_quality: float = 1.0
    w_latency: float = 0.15
    w_cost: float = 0.10
    lam_assign: float = 2.0
    lam_budget: float = 0.25


@dataclass
class Problem:
    tasks: list[SubTask]
    options: list[list[str]]          # resource keys per task
    obj: list[list[float]]            # objective coefficient per (task, option)
    cost: list[list[int]]
    qual: list[list[float]]
    lat: list[list[float]]
    budget: int
    weights: Weights
    budget_adjusted: bool = False
    rel_cost: list = field(default_factory=list)   # cost minus the task's cheapest option
    rel_budget: int = 0                            # budget minus sum of cheapest options

    @property
    def n_x(self) -> int:
        return sum(len(o) for o in self.options)

    @property
    def n_slack(self) -> int:
        return int(self.rel_budget).bit_length()

    @property
    def n_qubits(self) -> int:
        return self.n_x + self.n_slack


@dataclass
class SolverResult:
    name: str
    assignment: dict[int, str]
    objective: float
    cost: int
    mean_quality: float
    latency: float
    feasible: bool
    runtime: float
    extra: dict = field(default_factory=dict)


def build_problem(tasks: list[SubTask], budget: int, weights: Weights | None = None) -> Problem:
    weights = weights or Weights()
    options, obj, cost, qual, lat = [], [], [], [], []
    for t in tasks:
        cand = []
        for k, r in RESOURCES.items():
            if eligible(r, t):
                q = quality(r, t)
                o = (weights.w_quality * (1 - q) + weights.w_latency * r.latency / MAX_LAT
                     + weights.w_cost * r.cost / MAX_COST)
                cand.append((k, q, r.cost, r.latency, o))
        # prune dominated options (never worse in cost AND objective, strictly better in one)
        keep = [c for c in cand
                if not any((d[2] <= c[2] and d[4] <= c[4]) and (d[2] < c[2] or d[4] < c[4]) for d in cand)]
        options.append([c[0] for c in keep]); qual.append([c[1] for c in keep])
        cost.append([c[2] for c in keep]); lat.append([c[3] for c in keep]); obj.append([c[4] for c in keep])
    min_cost = sum(min(c) for c in cost)
    adjusted = budget < min_cost
    budget = int(min(max(budget, min_cost), config.MAX_BUDGET))
    rel_cost = [[ci - min(c) for ci in c] for c in cost]
    rel_budget = min(budget - min_cost, sum(max(r) for r in rel_cost))
    return Problem(tasks, options, obj, cost, qual, lat, budget, weights, adjusted, rel_cost, int(rel_budget))


# ----------------------------------------------------------------------------- evaluation
def evaluate(p: Problem, assignment: dict[int, str], name="", runtime=0.0, extra=None) -> SolverResult:
    o = c = q = l = 0.0
    for i, key in assignment.items():
        j = p.options[i].index(key)
        o += p.obj[i][j]; c += p.cost[i][j]; q += p.qual[i][j]; l += p.lat[i][j]
    n = max(1, len(assignment))
    return SolverResult(name, dict(assignment), o, int(c), q / n, l, c <= p.budget, runtime, extra or {})


def repair(p: Problem, assignment: dict[int, str]) -> dict[int, str]:
    """Make an assignment complete and budget-feasible with minimum objective damage."""
    a = dict(assignment)
    for i in range(len(p.tasks)):
        if i not in a:
            a[i] = p.options[i][int(np.argmin(p.obj[i]))]
    while sum(p.cost[i][p.options[i].index(a[i])] for i in a) > p.budget:
        best = None
        for i in a:
            j0 = p.options[i].index(a[i])
            for j, key in enumerate(p.options[i]):
                saved = p.cost[i][j0] - p.cost[i][j]
                if saved > 0:
                    ratio = (p.obj[i][j] - p.obj[i][j0]) / saved
                    if best is None or ratio < best[0]:
                        best = (ratio, i, key)
        if best is None:
            break
        a[best[1]] = best[2]
    return a


# ----------------------------------------------------------------------------- baselines
def solve_exact(p: Problem) -> SolverResult:
    t0 = time.perf_counter()
    best, best_o = None, float("inf")
    for combo in itertools.product(*[range(len(o)) for o in p.options]):
        c = sum(p.cost[i][j] for i, j in enumerate(combo))
        if c > p.budget:
            continue
        o = sum(p.obj[i][j] for i, j in enumerate(combo))
        if o < best_o:
            best, best_o = combo, o
    a = {i: p.options[i][j] for i, j in enumerate(best)}
    return evaluate(p, a, "Exact (brute force)", time.perf_counter() - t0)


def solve_greedy(p: Problem) -> SolverResult:
    t0 = time.perf_counter()
    a = {i: p.options[i][int(np.argmin(p.obj[i]))] for i in range(len(p.tasks))}
    return evaluate(p, repair(p, a), "Greedy + repair", time.perf_counter() - t0)


def solve_random(p: Problem, seed=0) -> SolverResult:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    a = {i: p.options[i][int(rng.integers(len(p.options[i])))] for i in range(len(p.tasks))}
    return evaluate(p, repair(p, a), "Random + repair", time.perf_counter() - t0)


def solve_sa(p: Problem, iters=3000, seed=0) -> SolverResult:
    """Simulated annealing over assignments, soft budget penalty (classical metaheuristic)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = len(p.tasks)
    idx = [int(rng.integers(len(o))) for o in p.options]

    def energy(ix):
        c = sum(p.cost[i][j] for i, j in enumerate(ix))
        return sum(p.obj[i][j] for i, j in enumerate(ix)) + 3 * p.weights.lam_budget * max(0, c - p.budget) ** 2

    e = energy(idx)
    best_idx, best_e = list(idx), e
    for k in range(iters):
        temp = 1.0 * (1 - k / iters) + 1e-3
        i = int(rng.integers(n))
        old = idx[i]
        idx[i] = int(rng.integers(len(p.options[i])))
        e2 = energy(idx)
        if e2 <= e or rng.random() < np.exp((e - e2) / temp):
            e = e2
            if e < best_e:
                best_idx, best_e = list(idx), e
        else:
            idx[i] = old
    a = {i: p.options[i][j] for i, j in enumerate(best_idx)}
    return evaluate(p, repair(p, a), "Simulated annealing", time.perf_counter() - t0)


# ----------------------------------------------------------------------------- QUBO + QAOA
def build_qubo(p: Problem):
    """Return (Q upper-triangular, offset, var_labels). Energy = sum Q_ii z_i + sum_{i<j} Q_ij z_i z_j + offset."""
    n = p.n_qubits
    Q = np.zeros((n, n))
    offset = 0.0
    labels, a_vec, pos = [], [], 0
    for i, opts in enumerate(p.options):
        start = pos
        for j, key in enumerate(opts):
            Q[pos, pos] += p.obj[i][j]
            labels.append(("x", i, key))
            a_vec.append(p.rel_cost[i][j])
            pos += 1
        lam = p.weights.lam_assign          # lam * (sum x - 1)^2
        for u in range(start, pos):
            Q[u, u] -= lam
            for v in range(u + 1, pos):
                Q[u, v] += 2 * lam
        offset += lam
    for k in range(p.n_slack):
        labels.append(("s", k, None))
        a_vec.append(2 ** k)
    a = np.array(a_vec, dtype=float)
    B, lb = float(p.rel_budget), p.weights.lam_budget   # lb * (a.z - B)^2
    for u in range(n):
        Q[u, u] += lb * (a[u] ** 2 - 2 * B * a[u])
        for v in range(u + 1, n):
            Q[u, v] += lb * 2 * a[u] * a[v]
    offset += lb * B ** 2
    return Q, offset, labels


def _diagonal(Q: np.ndarray, offset: float, chunk=1 << 16) -> np.ndarray:
    n = Q.shape[0]
    size = 1 << n
    diag = np.empty(size)
    shifts = np.arange(n)
    for s in range(0, size, chunk):
        idx = np.arange(s, min(s + chunk, size))
        bits = ((idx[:, None] >> shifts) & 1).astype(np.float64)
        diag[s:s + len(idx)] = np.sum((bits @ Q) * bits, axis=1) + offset
    return diag


def _groups(p: Problem):
    groups, pos = [], 0
    for opts in p.options:
        groups.append(list(range(pos, pos + len(opts))))
        pos += len(opts)
    return groups


def _initial_state(p: Problem, groups) -> np.ndarray:
    """Product of W-states (uniform one-hot superposition) per group, |+> on slack qubits."""
    n = p.n_qubits
    psi = np.zeros(1 << n, dtype=np.complex128)
    for combo in itertools.product(*groups):
        base = sum(1 << q for q in combo)
        for slack in range(1 << p.n_slack):
            psi[base | (slack << p.n_x)] = 1.0
    return psi / np.linalg.norm(psi)


def _pairs(g):
    """XY-mixer pairs for one group: ring for m>2, single pair for m=2, none for m=1."""
    if len(g) > 2:
        return [(g[k], g[(k + 1) % len(g)]) for k in range(len(g))]
    return [(g[0], g[1])] if len(g) == 2 else []


def _pair_tables(p: Problem, groups):
    """For each XY pair (a, b): indices with bits (a,b)=(0,1) and their partners (1,0)."""
    allidx = np.arange(1 << p.n_qubits)
    tables = []
    for g in groups:
        for a, b in _pairs(g):
            sel = allidx[(((allidx >> a) & 1) == 0) & (((allidx >> b) & 1) == 1)]
            tables.append((sel, sel ^ ((1 << a) | (1 << b))))
    return tables


def _apply_mixer(psi, beta, tables, n_x, n_slack, n):
    c, s = np.cos(beta), -1j * np.sin(beta)
    for lo, hi in tables:                       # XY (swap-like) mixer keeps one-hot subspace
        a, b = psi[lo].copy(), psi[hi].copy()
        psi[lo] = c * a + s * b
        psi[hi] = c * b + s * a
    for q in range(n_x, n_x + n_slack):         # standard X mixer on slack qubits
        v = psi.reshape(-1, 2, 1 << q)
        a, b = v[:, 0, :].copy(), v[:, 1, :].copy()
        v[:, 0, :] = c * a + s * b
        v[:, 1, :] = c * b + s * a


def _run_circuit(psi0, diag_scaled, params, layers, tables, p):
    psi = psi0.copy()
    for layer in range(layers):
        psi *= np.exp(-1j * params[layer] * diag_scaled)
        _apply_mixer(psi, params[layers + layer], tables, p.n_x, p.n_slack, p.n_qubits)
    return psi


def _decode(p: Problem, labels, state_idx: int):
    chosen: dict[int, list[str]] = {}
    for q, lab in enumerate(labels):
        if lab[0] == "x" and (state_idx >> q) & 1:
            chosen.setdefault(lab[1], []).append(lab[2])
    if len(chosen) != len(p.tasks) or any(len(v) != 1 for v in chosen.values()):
        return None
    return {i: v[0] for i, v in chosen.items()}


def solve_qaoa(p: Problem, layers=2, restarts=3, maxiter=100, shots=4096, seed=0) -> SolverResult:
    t0 = time.perf_counter()
    n = p.n_qubits
    if n > config.MAX_QUBITS:
        raise ValueError(f"{n} qubits exceeds simulator limit {config.MAX_QUBITS}")
    Q, offset, labels = build_qubo(p)
    diag = _diagonal(Q, offset)
    groups = _groups(p)
    psi0 = _initial_state(p, groups)
    tables = _pair_tables(p, groups)
    feas_mask = np.abs(psi0) > 0                      # one-hot subspace
    scale = max(float(np.max(np.abs(diag[feas_mask]))), 1e-9)
    ds = diag / scale
    rng = np.random.default_rng(seed)
    history: list[float] = []

    def expectation(params):
        psi = _run_circuit(psi0, ds, params, layers, tables, p)
        val = float(np.real(np.vdot(psi, ds * psi)))
        history.append(val * scale)
        return val

    best_params, best_val = None, float("inf")
    for r in range(restarts):
        if r == 0:   # linear-ramp (annealing-inspired) initialisation
            x0 = np.concatenate([np.linspace(0.3, 1.5, layers), np.linspace(0.8, 0.2, layers)])
        else:
            x0 = rng.uniform(0, np.pi, 2 * layers)
        res = minimize(expectation, x0, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.5})
        if res.fun < best_val:
            best_val, best_params = float(res.fun), res.x

    psi = _run_circuit(psi0, ds, best_params, layers, tables, p)
    probs = np.abs(psi) ** 2
    probs /= probs.sum()
    sampled = rng.choice(probs.size, size=shots, p=probs)        # emulate measurement shots
    uniq, counts = np.unique(sampled, return_counts=True)

    best, n_feasible = None, 0
    for s, cnt in zip(uniq, counts):                              # classical post-selection
        a = _decode(p, labels, int(s))
        if a is None:
            continue
        r = evaluate(p, a)
        if r.feasible:
            n_feasible += int(cnt)
            if best is None or r.objective < best.objective:
                best = r
    repaired = False
    if best is None:
        a = _decode(p, labels, int(uniq[np.argmax(counts)])) or {}
        best = evaluate(p, repair(p, a))
        repaired = True

    order = np.argsort(-probs)[:10]
    best.name = f"QAOA (p={layers}, simulated)"
    best.runtime = time.perf_counter() - t0
    best.extra = {
        "qubits": n, "layers": layers, "shots": shots, "history": history, "repaired": repaired,
        "expected_energy": best_val * scale, "feasible_shot_fraction": n_feasible / shots,
        "top_states": [(format(int(s), f"0{n}b"), float(probs[s])) for s in order],
        "params": [float(x) for x in best_params],
    }
    return best


def run_all(p: Problem, layers=2, seed=0, restarts=3, maxiter=100, backend="aer", noise=0.0) -> dict[str, SolverResult]:
    """Run all solvers. backend: "aer" (Qiskit + Qiskit Aer, falls back to NumPy if unavailable) or "numpy"."""
    out = {"exact": solve_exact(p), "greedy": solve_greedy(p), "random": solve_random(p, seed),
           "sa": solve_sa(p, seed=seed)}
    if p.n_qubits <= config.MAX_QUBITS:
        reason = None
        if backend == "aer":
            try:
                from qiskit_qaoa import solve_qaoa_aer
                out["qaoa"] = solve_qaoa_aer(p, layers=layers, restarts=restarts, maxiter=maxiter,
                                             seed=seed, noise=noise)
            except Exception as exc:   # Qiskit missing/incompatible: keep the app usable
                reason = f"{type(exc).__name__}: {exc}"[:300]
        if "qaoa" not in out:
            out["qaoa"] = solve_qaoa(p, layers=layers, seed=seed, restarts=restarts, maxiter=maxiter)
            if reason:
                out["qaoa"].extra["fallback_reason"] = reason
    return out
