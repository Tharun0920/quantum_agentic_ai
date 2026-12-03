"""Resources the agent can assign sub-tasks to (LLMs on NVIDIA + a calculator tool)."""
from __future__ import annotations

from dataclasses import dataclass, field

import config

TASK_TYPES = ("general", "reasoning", "coding", "math", "writing")


@dataclass(frozen=True)
class Resource:
    key: str
    label: str
    kind: str            # "model" or "tool"
    model: str | None
    cost: int            # abstract cost units per call (integer for QUBO budget encoding)
    latency: float       # relative latency
    strength: int        # highest task complexity (1-5) handled without quality loss
    skill: dict = field(default_factory=dict)  # task type -> base quality in [0, 1]


RESOURCES: dict[str, Resource] = {
    "nano": Resource("nano", "Fast LLM (8B)", "model", None, 1, 1.0, 2,
                     {"general": .75, "reasoning": .55, "coding": .50, "math": .50, "writing": .70}),
    "pro": Resource("pro", "Large LLM (70B)", "model", None, 4, 3.0, 5,
                    {"general": .95, "reasoning": .93, "coding": .85, "math": .88, "writing": .95}),
    "code": Resource("code", "Code LLM (32B)", "model", None, 3, 2.0, 4,
                     {"general": .60, "reasoning": .60, "coding": .95, "math": .70, "writing": .50}),
    "calc": Resource("calc", "Exact calculator tool", "tool", None, 0, 0.1, 5, {"math": 1.0}),
}
MAX_COST = max(r.cost for r in RESOURCES.values())
MAX_LAT = max(r.latency for r in RESOURCES.values())


@dataclass
class SubTask:
    id: int
    description: str
    type: str = "general"
    complexity: int = 2
    expression: str | None = None   # only for pure arithmetic sub-tasks


def eligible(res: Resource, task: SubTask) -> bool:
    if res.kind == "tool":
        return task.type == "math" and bool(task.expression)
    return task.type in res.skill


def quality(res: Resource, task: SubTask) -> float:
    base = res.skill.get(task.type, 0.0)
    return max(0.0, base * (1 - 0.12 * max(0, task.complexity - res.strength)))
