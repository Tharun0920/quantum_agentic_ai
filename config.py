"""Central configuration. All values can be overridden with environment variables."""
import os

try:  # optional .env support
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")

# Model IDs are discovered at runtime from NVIDIA's live catalog (see models.py), because NVIDIA
# retires models regularly (e.g. meta/llama-3.3-70b-instruct hit end-of-life on 2026-08-26).
# To pin a model, set MODEL_NANO / MODEL_PRO / MODEL_CODE / MODEL_PLANNER in .env.

MAX_SUBTASKS = 4      # planner output is truncated to this many sub-tasks
MAX_QUBITS = 20       # statevector simulator limit (2^20 amplitudes ~ 16 MB)
MAX_BUDGET = 15       # budget in abstract "cost units" (slack register <= 4 qubits)
REQUEST_TIMEOUT = 90  # seconds
