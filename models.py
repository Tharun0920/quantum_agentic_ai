"""Pick LLM model IDs from NVIDIA's *live* catalog so retired models (HTTP 410) never break the app.

Priority per tier: 1) env override (MODEL_NANO / MODEL_PRO / MODEL_CODE / MODEL_PLANNER),
2) newest preferred IDs that are currently listed (prefix match, so e.g. a future
"nvidia/nemotron-4-super-..." is adopted automatically), 3) size-based heuristic over the live list.
"""
from __future__ import annotations

import os
import re

# Newest first. Verified against build.nvidia.com coverage as of early Dec 2026:
#  - Nemotron 3 Ultra 550B-A55B (flagship, free endpoint) - Nemotron 3.5 Lightning 30B-A3B (fast agentic)
#  - Nemotron 3.5 Bolt E4B (compact)                       - Nemotron 4 Super announced for early 2027
PREFERRED = {
    "pro": ["nvidia/nemotron-4-super", "nvidia/nemotron-3-ultra", "nvidia/nemotron-3-super"],
    "nano": ["nvidia/nemotron-3.5-bolt", "nvidia/nemotron-3.5-lightning"],
    "code": ["poolside/laguna", "qwen/qwen3-coder", "qwen/qwen2.5-coder", "nvidia/nemotron-3.5-lightning"],
    "planner": ["nvidia/nemotron-3.5-lightning", "nvidia/nemotron-3.5-bolt"],
}
_NOT_CHAT = ("embed", "rerank", "guard", "safety", "reward", "parse", "clip", "vision", "-vl", "vlm",
             "retriev", "asr", "tts", "speech", "translate", "diffusion", "image", "audio", "whisper",
             "detector", "ocr", "genmol", "molmim", "bge", "pii", "topic-control", "riva", "canary",
             "parakeet", "cosmos", "stable", "flux", "sdxl", "voicechat", "decision", "omni")
_REASONING = ("r1", "reasoning", "thinking", "qwq")
_SIZE = re.compile(r"(?<![a-z])(\d+(?:\.\d+)?)b(?![a-z])")
ENV = {"nano": "MODEL_NANO", "pro": "MODEL_PRO", "code": "MODEL_CODE", "planner": "MODEL_PLANNER"}


def _size(mid: str) -> float | None:
    m = _SIZE.search(mid.lower())
    return float(m.group(1)) if m else None


def chat_candidates(ids: list[str], exclude: set[str] = frozenset()) -> list[str]:
    return [i for i in ids if i not in exclude and not any(k in i.lower() for k in _NOT_CHAT)]


def _first_pref(tier: str, cands: list[str]) -> str | None:
    for prefix in PREFERRED[tier]:
        hits = sorted(c for c in cands if c == prefix or c.startswith(prefix))
        if hits:
            return hits[-1]          # lexicographically latest version of that family
    return None


def resolve(ids: list[str] | None, exclude: set[str] = frozenset()) -> dict[str, str]:
    """ids = live catalog IDs (or None if the catalog could not be fetched)."""
    cands = chat_candidates(ids, exclude) if ids else []
    plain = [c for c in cands if not any(k in c.lower() for k in _REASONING)]
    out: dict[str, str] = {}
    for tier in ("pro", "nano", "code", "planner"):
        env = os.getenv(ENV[tier])
        if env:
            out[tier] = env
            continue
        pref = _first_pref(tier, cands)
        if pref:
            out[tier] = pref
            continue
        if not ids:   # catalog unreachable: best known static guesses
            static = {"pro": "nvidia/nemotron-3-ultra-550b-a55b", "nano": "nvidia/nemotron-3.5-bolt-e4b",
                      "code": "nvidia/nemotron-3.5-lightning-30b-a3b",
                      "planner": "nvidia/nemotron-3.5-lightning-30b-a3b"}
            out[tier] = static[tier]
            continue
        sized = [(c, _size(c)) for c in plain if _size(c)]
        if tier == "pro":
            pool = [c for c, s in sized if s <= 700]
            out[tier] = max(pool, key=_size) if pool else (plain[0] if plain else "")
        elif tier in ("nano", "planner"):
            pool = [c for c, s in sized if 3 <= s <= 40]
            out[tier] = min(pool, key=_size) if pool else out.get("pro", "")
        else:
            coders = [c for c in plain if any(k in c.lower() for k in ("coder", "code", "laguna"))]
            out[tier] = max(coders, key=lambda c: _size(c) or 0) if coders else out.get("pro", "")
    return out
