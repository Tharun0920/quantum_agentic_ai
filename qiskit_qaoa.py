"""
QAOA on Qiskit + Qiskit Aer for the agent-orchestration QUBO.

Circuit (p layers):  W-state preparation per sub-task group  ->  H on slack qubits  ->
  repeat p times:  cost layer  exp(-i*gamma*H_C)  [RZ, RZZ]
                   mixer       XX+YY (XXPlusYYGate) ring inside each group + RX on slack qubits
The XY mixer preserves the one-hot assignment constraint (Quantum Alternating Operator Ansatz).

Optimisation loop:  COBYLA minimises <H_C>.
  * ideal mode  : exact expectation from the Aer statevector (save_statevector)
  * noisy mode  : depolarising NoiseModel, expectation estimated from measurement counts
Final answer     : measurement shots on Aer, then classical post-selection of the best feasible bitstring.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

import config
from quantum_optimizer import (Problem, SolverResult, _decode, _diagonal, _groups, _initial_state,
                               _pairs, build_qubo, evaluate, repair)


def aer_status() -> tuple[bool, str]:
    try:
        import qiskit
        import qiskit_aer
        return True, f"qiskit {qiskit.__version__} · qiskit-aer {qiskit_aer.__version__}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def qubo_to_ising(Q: np.ndarray, offset: float):
    """z_i = (1 - Z_i)/2  ->  E = const + sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j."""
    n = Q.shape[0]
    const, h, J = float(offset), np.zeros(n), {}
    for i in range(n):
        const += Q[i, i] / 2
        h[i] -= Q[i, i] / 2
        for j in range(i + 1, n):
            q = Q[i, j]
            if q != 0:
                const += q / 4
                h[i] -= q / 4
                h[j] -= q / 4
                J[(i, j)] = q / 4
    return const, h, J


def build_circuit(p: Problem, Q: np.ndarray, offset: float, layers: int, scale: float):
    """Parameterised QAOA circuit. Parameter order: gammas (p) then betas (p)."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    from qiskit.circuit.library import XXPlusYYGate

    n = p.n_qubits
    _, h, J = qubo_to_ising(Q, offset)
    gam, bet = ParameterVector("gamma", layers), ParameterVector("beta", layers)
    qc = QuantumCircuit(n, name="QAOA")
    groups = _groups(p)
    for g in groups:                                    # W-state = uniform one-hot superposition
        if len(g) == 1:
            qc.x(g[0])
        else:
            vec = np.zeros(1 << len(g), dtype=complex)
            for k in range(len(g)):
                vec[1 << k] = 1 / np.sqrt(len(g))
            qc.prepare_state(vec, g)
    for q in range(p.n_x, n):                           # slack register in |+>
        qc.h(q)
    for layer in range(layers):
        for i in range(n):                              # cost layer
            if abs(h[i]) > 1e-12:
                qc.rz(2 * gam[layer] * float(h[i] / scale), i)
        for (i, j), jij in J.items():
            qc.rzz(2 * gam[layer] * float(jij / scale), i, j)
        for g in groups:                                # constraint-preserving mixer
            for a, b in _pairs(g):
                qc.append(XXPlusYYGate(2 * bet[layer]), [a, b])
        for q in range(p.n_x, n):
            qc.rx(2 * bet[layer], q)
    return qc, list(gam) + list(bet)


class AerRunner:
    """Transpiles once, binds parameters per evaluation, runs on Qiskit Aer."""

    def __init__(self, qc, params, noise: float, seed: int, shots: int):
        from qiskit import transpile
        from qiskit_aer import AerSimulator
        self.params, self.shots, self.noise = params, shots, noise
        self.ideal = AerSimulator(method="statevector", seed_simulator=seed)
        sv = qc.copy()
        sv.save_statevector()
        self.sv = transpile(sv, self.ideal, optimization_level=1, seed_transpiler=seed)
        meas = qc.copy()
        meas.measure_all()
        if noise > 0:
            from qiskit_aer.noise import NoiseModel, depolarizing_error
            nm = NoiseModel()
            nm.add_all_qubit_quantum_error(depolarizing_error(noise / 10, 1), ["id", "rz", "sx", "x"])
            nm.add_all_qubit_quantum_error(depolarizing_error(noise, 2), ["cx"])
            self.sampler = AerSimulator(noise_model=nm, seed_simulator=seed)
        else:
            self.sampler = self.ideal
        self.meas = transpile(meas, self.sampler, optimization_level=1, seed_transpiler=seed)

    def _bind(self, circ, values):
        return circ.assign_parameters(dict(zip(self.params, map(float, values))))

    def statevector(self, values) -> np.ndarray:
        res = self.ideal.run(self._bind(self.sv, values)).result()
        return np.asarray(res.get_statevector().data)

    def counts(self, values, shots=None) -> dict[int, int]:
        res = self.sampler.run(self._bind(self.meas, values), shots=shots or self.shots).result()
        return {int(k.replace(" ", ""), 2): v for k, v in res.get_counts().items()}


def solve_qaoa_aer(p: Problem, layers=2, restarts=3, maxiter=100, shots=4096, noise=0.0, seed=0) -> SolverResult:
    t0 = time.perf_counter()
    n = p.n_qubits
    if n > config.MAX_QUBITS:
        raise ValueError(f"{n} qubits exceeds simulator limit {config.MAX_QUBITS}")
    Q, offset, labels = build_qubo(p)
    diag = _diagonal(Q, offset)
    groups = _groups(p)
    feas = np.abs(_initial_state(p, groups)) > 0
    scale = max(float(np.max(np.abs(diag[feas]))), 1e-9)
    ds = diag / scale

    qc, params = build_circuit(p, Q, offset, layers, scale)
    runner = AerRunner(qc, params, noise, seed, shots)
    rng = np.random.default_rng(seed)
    history: list[float] = []
    opt_shots = max(1024, shots // 2)

    def expectation(x):
        if noise > 0:                       # hardware-like: estimate from shots
            c = runner.counts(x, opt_shots)
            val = sum(ds[i] * v for i, v in c.items()) / sum(c.values())
        else:                               # ideal: exact from Aer statevector
            psi = runner.statevector(x)
            val = float(np.real(np.sum(np.abs(psi) ** 2 * ds)))
        history.append(val * scale)
        return float(val)

    best_x, best_val = None, float("inf")
    for r in range(restarts):
        if r == 0:
            x0 = np.concatenate([np.linspace(0.3, 1.5, layers), np.linspace(0.8, 0.2, layers)])
        else:
            x0 = rng.uniform(0, np.pi, 2 * layers)
        res = minimize(expectation, x0, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.5})
        if res.fun < best_val:
            best_val, best_x = float(res.fun), res.x

    counts = runner.counts(best_x, shots)    # final measurement shots on Aer
    best, n_feasible = None, 0
    for s, cnt in counts.items():
        a = _decode(p, labels, s)
        if a is None:
            continue
        r = evaluate(p, a)
        if r.feasible:
            n_feasible += cnt
            if best is None or r.objective < best.objective:
                best = r
    repaired = False
    if best is None:
        top = max(counts, key=counts.get)
        best = evaluate(p, repair(p, _decode(p, labels, top) or {}))
        repaired = True

    top10 = sorted(counts.items(), key=lambda kv: -kv[1])[:10]
    tc = runner.meas
    best.name = f"QAOA (Qiskit Aer, p={layers}{', noisy' if noise > 0 else ''})"
    best.runtime = time.perf_counter() - t0
    best.extra = {
        "backend": "qiskit-aer", "qubits": n, "layers": layers, "shots": shots, "noise": noise,
        "history": history, "repaired": repaired, "expected_energy": best_val * scale,
        "feasible_shot_fraction": n_feasible / sum(counts.values()),
        "top_states": [(format(s, f"0{n}b"), c / sum(counts.values())) for s, c in top10],
        "params": [float(v) for v in best_x],
        "depth": int(tc.depth()), "gate_counts": {k: int(v) for k, v in tc.count_ops().items()},
        "circuit_text": str(build_circuit(p, Q, offset, 1, scale)[0].draw("text", fold=120)),
    }
    return best
