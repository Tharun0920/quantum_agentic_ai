"""Run: python tests/test_core.py   (no API key or Streamlit needed; LLM is mocked)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from agent import QuantumAgent, Settings, parse_plan
from quantum_optimizer import (build_problem, build_qubo, solve_exact, solve_qaoa, _diagonal, _decode)
from resources import SubTask
from tools import CalcError, safe_eval


def test_calculator():
    assert safe_eval("2+3*4") == 14
    assert abs(safe_eval("sqrt(16)+2^3") - 12) < 1e-9
    for bad in ["__import__('os')", "2**99999", "open('x')", "1/0"]:
        try:
            safe_eval(bad); raise AssertionError(bad)
        except CalcError:
            pass


def test_qubo_matches_objective():
    tasks = [SubTask(1, "a", "reasoning", 5), SubTask(2, "b", "coding", 3), SubTask(3, "c", "writing", 2)]
    p = build_problem(tasks, 8)
    Q, off, labels = build_qubo(p)
    diag = _diagonal(Q, off)
    ex = solve_exact(p)
    # find QUBO energy of the exact optimum with the best slack setting
    best = np.inf
    for s in range(1 << p.n_qubits):
        a = _decode(p, labels, s)
        if a == ex.assignment:
            best = min(best, diag[s])
    assert abs(best - ex.objective) < 1e-6, (best, ex.objective)  # penalties vanish at feasibility


def test_qaoa_finds_feasible_optimum():
    tasks = [SubTask(1, "a", "reasoning", 5), SubTask(2, "b", "coding", 4), SubTask(3, "c", "writing", 2)]
    p = build_problem(tasks, 7)
    r = solve_qaoa(p, layers=2, seed=1)
    assert r.feasible and not r.extra["repaired"]
    assert abs(r.objective - solve_exact(p).objective) < 1e-6


class MockLLM:
    def chat(self, model, messages, **kw):
        if "planning module" in messages[0]["content"]:
            return ('{"subtasks":[{"description":"Compute 37*91","type":"math","complexity":1,"expression":"37*91"},'
                    '{"description":"Explain binary search","type":"general","complexity":2,"expression":""}]}')
        return "mock result"

    def stream(self, model, messages, **kw):
        yield from ["final ", "answer"]


def test_agent_end_to_end():
    agent = QuantumAgent(MockLLM(), {'nano':'n','pro':'p','code':'c','planner':'n'})
    plan = agent.plan("What is 37*91 and explain binary search", [], Settings(budget=6))
    assert len(plan.tasks) == 2 and plan.chosen.feasible
    assert plan.chosen.assignment[0] == "calc"           # exact tool dominates for pure arithmetic
    out = "".join(agent.stream_answer(plan, []))
    assert out == "final answer" and len(plan.executed) == 2


def test_parse_plan_fallback():
    t = parse_plan("garbage not json", "hello")
    assert len(t) == 1 and t[0].description == "hello"


def test_model_resolver():
    import models
    live = ["nvidia/nemotron-3-ultra-550b-a55b", "nvidia/nemotron-3-super-120b-a12b",
            "nvidia/nemotron-3.5-lightning-30b-a3b", "nvidia/nemotron-3.5-bolt-e4b",
            "nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nemotron-3.5-embed-8b",
            "qwen/qwen3-coder-480b-a35b-instruct", "deepseek-ai/deepseek-r1"]
    m = models.resolve(live)
    assert m["pro"] == "nvidia/nemotron-3-ultra-550b-a55b", m
    assert m["nano"] == "nvidia/nemotron-3.5-bolt-e4b" and m["planner"] == "nvidia/nemotron-3.5-lightning-30b-a3b"
    assert "coder" in m["code"]
    m4 = models.resolve(live + ["nvidia/nemotron-4-super-xyz"])          # future model adopted automatically
    assert m4["pro"] == "nvidia/nemotron-4-super-xyz"
    m2 = models.resolve(["acme/big-70b-instruct", "acme/small-8b-instruct", "acme/x-embed-1b"])  # heuristic
    assert m2["pro"] == "acme/big-70b-instruct" and m2["nano"] == "acme/small-8b-instruct"
    m3 = models.resolve(live, exclude={"nvidia/nemotron-3-ultra-550b-a55b"})
    assert m3["pro"] == "nvidia/nemotron-3-super-120b-a12b"


def test_ising_matches_qubo():
    from qiskit_qaoa import qubo_to_ising
    tasks = [SubTask(1, "a", "reasoning", 5), SubTask(2, "b", "coding", 3)]
    p = build_problem(tasks, 6)
    Q, off, _ = build_qubo(p)
    diag = _diagonal(Q, off)
    const, h, J = qubo_to_ising(Q, off)
    n = Q.shape[0]
    for s in range(1 << n):
        z = np.array([1 - 2 * ((s >> q) & 1) for q in range(n)])   # Z eigenvalue: +1 for bit 0
        e = const + float(h @ z) + sum(v * z[i] * z[j] for (i, j), v in J.items())
        assert abs(e - diag[s]) < 1e-9


def test_aer_backend_or_fallback():
    from qiskit_qaoa import aer_status
    from quantum_optimizer import run_all
    tasks = [SubTask(1, "a", "reasoning", 5), SubTask(2, "b", "coding", 4), SubTask(3, "c", "writing", 2)]
    p = build_problem(tasks, 7)
    res = run_all(p, backend="aer", seed=2)
    q = res["qaoa"]
    assert q.feasible and abs(q.objective - res["exact"].objective) < 1e-6
    if aer_status()[0]:
        assert q.extra.get("backend") == "qiskit-aer"
    else:                                   # Qiskit not installed: must degrade gracefully
        assert "fallback_reason" in q.extra


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
