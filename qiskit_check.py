"""Sanity check: Qiskit Aer circuit must reproduce the NumPy reference QAOA exactly.
Run:  python qiskit_check.py      (prints PASS/FAIL)"""
import numpy as np

from qiskit_qaoa import AerRunner, aer_status, build_circuit, solve_qaoa_aer
from quantum_optimizer import (_apply_mixer, _diagonal, _groups, _initial_state, _pair_tables,
                               _run_circuit, build_problem, build_qubo, solve_exact)
from resources import SubTask

ok, info = aer_status()
print("Qiskit:", info)
assert ok, "Install: pip install qiskit qiskit-aer"

tasks = [SubTask(1, "a", "reasoning", 5), SubTask(2, "b", "coding", 4), SubTask(3, "c", "writing", 2)]
p = build_problem(tasks, 7)
Q, off, labels = build_qubo(p)
diag = _diagonal(Q, off)
groups = _groups(p)
psi0 = _initial_state(p, groups)
scale = float(np.max(np.abs(diag[np.abs(psi0) > 0])))
ds = diag / scale
tables = _pair_tables(p, groups)

layers = 2
qc, params = build_circuit(p, Q, off, layers, scale)
runner = AerRunner(qc, params, noise=0.0, seed=1, shots=2048)
rng = np.random.default_rng(0)
for t in range(3):
    x = rng.uniform(0, 3, 2 * layers)
    ref = _run_circuit(psi0, ds, x, layers, tables, p)
    aer = runner.statevector(x)
    e_ref = float(np.real(np.vdot(ref, ds * ref)))
    e_aer = float(np.sum(np.abs(aer) ** 2 * ds))
    print(f"params#{t}: numpy={e_ref:.6f} aer={e_aer:.6f}")
    assert abs(e_ref - e_aer) < 1e-6, "Aer circuit differs from NumPy reference"

r = solve_qaoa_aer(p, layers=2, seed=1)
print(r.name, r.assignment, "feasible:", r.feasible, "repaired:", r.extra["repaired"],
      "depth:", r.extra["depth"])
assert abs(r.objective - solve_exact(p).objective) < 1e-6
print("PASS")
