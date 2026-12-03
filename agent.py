"""Quantum-orchestrated LLM agent: plan (LLM) -> optimise (QAOA/QUBO) -> execute (LLM/tools) -> answer."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Iterator

import config
import models as model_registry
from llm_client import LLMError, NvidiaLLM
from quantum_optimizer import (Problem, SolverResult, Weights, build_problem, evaluate,
                               run_all, repair)
from resources import RESOURCES, TASK_TYPES, SubTask
from tools import CalcError, is_calculable, safe_eval

PLANNER_SYSTEM = """You are the planning module of an AI assistant. Break the user's latest request into
the MINIMUM number of independent sub-tasks (1 to {max_n}). For simple questions or small talk use exactly 1.
Return ONLY valid JSON, no markdown, in this schema:
{{"subtasks":[{{"description":"<what to do>","type":"general|reasoning|coding|math|writing",
"complexity":<1-5>,"expression":"<pure arithmetic expression or empty>"}}]}}
Rules: complexity 1=trivial, 5=expert. Use "expression" ONLY when the sub-task is a pure numeric
calculation (e.g. "37*91+12"); otherwise use an empty string. Use the conversation context to resolve
references like "it" or "that"."""


@dataclass
class Settings:
    budget: int = 8
    solver: str = "qaoa"            # qaoa | sa | greedy | exact
    layers: int = 2
    backend: str = "aer"            # aer (Qiskit + Qiskit Aer) | numpy
    noise: float = 0.0              # 2-qubit depolarising error rate for the noisy Aer simulation
    seed: int = 7
    weights: Weights = field(default_factory=Weights)


@dataclass
class Plan:
    query: str
    tasks: list[SubTask]
    problem: Problem
    results: dict[str, SolverResult]
    chosen: SolverResult
    solver_key: str
    notes: list[str] = field(default_factory=list)
    planner_raw: str = ""
    executed: list[dict] = field(default_factory=list)


def parse_plan(raw: str, query: str) -> list[SubTask]:
    """Robustly parse planner JSON; fall back to a single general sub-task."""
    tasks: list[SubTask] = []
    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if match:
        try:
            for i, st in enumerate(json.loads(match.group(0)).get("subtasks", []), 1):
                ttype = st.get("type", "general")
                ttype = ttype if ttype in TASK_TYPES else "general"
                try:
                    cx = int(st.get("complexity", 2))
                except (TypeError, ValueError):
                    cx = 2
                expr = st.get("expression") or None
                expr = expr if (ttype == "math" and is_calculable(expr)) else None
                desc = str(st.get("description", "")).strip()[:500]
                if desc:
                    tasks.append(SubTask(i, desc, ttype, min(5, max(1, cx)), expr))
        except (json.JSONDecodeError, AttributeError):
            tasks = []
    if not tasks:
        tasks = [SubTask(1, query[:500], "general", 2)]
    return tasks[:config.MAX_SUBTASKS]


class QuantumAgent:
    def __init__(self, llm: NvidiaLLM, models: dict | None = None):
        self.llm = llm
        self.models = models or model_registry.resolve(llm.list_models())
        self._failed: set[str] = set()

    def _refresh_models(self, failed_id: str) -> None:
        """A model returned 404/410: re-resolve from the live catalog, excluding it."""
        self._failed.add(failed_id)
        self.models = model_registry.resolve(self.llm.list_models(), exclude=self._failed)

    def _chat(self, tier: str, msgs, **kw) -> str:
        mid = self.models[tier]
        try:
            return self.llm.chat(mid, msgs, **kw)
        except LLMError as exc:
            if not exc.retired:
                raise
            self._refresh_models(mid)
            return self.llm.chat(self.models[tier], msgs, **kw)

    def _stream(self, tier: str, msgs, fallback_tier: str = "nano", **kw):
        mid = self.models[tier]
        try:
            yield from self.llm.stream(mid, msgs, fallback_model=self.models[fallback_tier], **kw)
        except LLMError as exc:
            if not exc.retired:
                raise
            self._refresh_models(mid)
            yield from self.llm.stream(self.models[tier], msgs, fallback_model=self.models[fallback_tier], **kw)

    # ---------------------------------------------------------------- planning + optimisation
    def plan(self, query: str, history: list[dict], settings: Settings) -> Plan:
        ctx = _history_text(history)
        msgs = [{"role": "system", "content": PLANNER_SYSTEM.format(max_n=config.MAX_SUBTASKS)},
                {"role": "user", "content": f"Conversation so far:\n{ctx}\n\nLatest request:\n{query}"}]
        notes: list[str] = []
        try:
            raw = self._chat("planner", msgs, temperature=0.0, max_tokens=500)
        except LLMError as exc:
            raw = ""
            notes.append(f"Planner unavailable ({exc}); using a single sub-task.")
        tasks = parse_plan(raw, query)

        problem = build_problem(tasks, settings.budget, settings.weights)
        if problem.budget_adjusted:
            notes.append(f"Budget raised to the minimum feasible value ({problem.budget}).")
        results = run_all(problem, layers=settings.layers, seed=settings.seed,
                          backend=settings.backend, noise=settings.noise)
        key = settings.solver if settings.solver in results else "sa"
        if settings.solver == "qaoa" and "qaoa" not in results:
            notes.append(f"{problem.n_qubits} qubits exceed the simulator limit; used simulated annealing.")
        chosen = results[key]
        fb = results.get("qaoa").extra.get("fallback_reason") if "qaoa" in results else None
        if fb and settings.backend == "aer":
            notes.append(f"Qiskit Aer unavailable, used the NumPy simulator instead ({fb}).")
        if chosen.extra.get("repaired"):
            notes.append("QAOA found no feasible sample; classical repair was applied.")
        return Plan(query, tasks, problem, results, chosen, key, notes, raw)

    # ---------------------------------------------------------------- execution
    def _run_subtask(self, plan: Plan, idx: int, prior: list[str]) -> str:
        task = plan.tasks[idx]
        key = plan.chosen.assignment[idx]
        res = RESOURCES[key]
        if res.kind == "tool":
            try:
                out = safe_eval(task.expression)
                plan.executed.append({"task": task.id, "resource": key, "fallback": False})
                return f"{task.expression} = {out}"
            except CalcError:
                res, key = RESOURCES["pro"], "pro"
                plan.executed.append({"task": task.id, "resource": key, "fallback": True})
        else:
            plan.executed.append({"task": task.id, "resource": key, "fallback": False})
        context = "\n".join(f"- {p}" for p in prior) or "none"
        msgs = [{"role": "system", "content": "You complete one sub-task of a larger request. Be accurate and concise."},
                {"role": "user", "content": f"Original request: {plan.query}\nResults so far:\n{context}\n\n"
                                            f"Your sub-task: {task.description}"}]
        return self._chat(res.key, msgs, max_tokens=900)

    def stream_answer(self, plan: Plan, history: list[dict]) -> Iterator[str]:
        """Execute the optimised plan and stream the final answer."""
        convo = [{"role": m["role"], "content": m["content"]} for m in history[-8:]]
        if len(plan.tasks) == 1:
            key = plan.chosen.assignment[0]
            res = RESOURCES[key]
            if res.kind == "tool":
                try:
                    out = safe_eval(plan.tasks[0].expression)
                    plan.executed.append({"task": 1, "resource": key, "fallback": False})
                    yield f"**{plan.tasks[0].expression} = {out}**"
                    return
                except CalcError:
                    res = RESOURCES["pro"]
            plan.executed.append({"task": 1, "resource": res.key, "fallback": False})
            system = {"role": "system", "content": "You are a helpful, accurate AI assistant."}
            yield from self._stream(res.key, [system] + convo + [{"role": "user", "content": plan.query}],
                                    fallback_tier="pro")
            return

        outputs: list[str] = []
        for i in range(len(plan.tasks)):
            outputs.append(f"[{plan.tasks[i].description}] -> {self._run_subtask(plan, i, outputs)}")
        system = {"role": "system", "content": (
            "You are a helpful AI assistant. Combine the sub-task results into one coherent, well-structured "
            "final answer to the user's request. Do not mention sub-tasks, models, or internal planning.")}
        user = {"role": "user", "content": f"Request: {plan.query}\n\nSub-task results:\n" + "\n\n".join(outputs)}
        yield from self._stream("pro", [system] + convo[:-1][-4:] + [user], fallback_tier="nano")


def _history_text(history: list[dict], n=4, limit=300) -> str:
    return "\n".join(f"{m['role']}: {m['content'][:limit]}" for m in history[-n:]) or "(none)"


def plan_to_rows(plan: Plan) -> list[dict]:
    rows = []
    for i, t in enumerate(plan.tasks):
        a = plan.chosen.assignment[i]
        rows.append({"#": t.id, "Sub-task": t.description[:90], "Type": t.type, "Complexity": t.complexity,
                     "Assigned to": RESOURCES[a].label})
    return rows
