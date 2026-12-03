# Quantum Agentic AI — LLM agent with QAOA orchestration (NVIDIA NIM + Streamlit)

A general-purpose chat assistant (like ChatGPT/Claude/Gemini/Grok). For every request:

1. **Plan** – an NVIDIA-hosted LLM splits the request into 1-4 typed sub-tasks (JSON).
2. **Optimise** – assignment of sub-tasks to resources (8B / 70B / code LLM / exact calculator) under a
   global cost budget is encoded as a **QUBO** and solved with **QAOA** (NumPy statevector simulation,
   W-state init + XY ring mixer so one-hot constraints always hold). Baselines: exact, greedy, SA, random.
3. **Execute** – sub-tasks run on the assigned resources; the large model streams the final answer.
4. **Report** – the UI shows the plan, solver comparison, QAOA convergence and measured bitstrings.

## Run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # put your NVIDIA_API_KEY (from build.nvidia.com) in it
streamlit run app.py
```
Verify the Qiskit circuit: `python qiskit_check.py` (must print PASS)
Offline tests / benchmark (no key): `python tests/test_core.py` · `python benchmark.py`

## Files
`app.py` UI · `agent.py` plan/execute · `quantum_optimizer.py` QUBO + NumPy QAOA + baselines · `qiskit_qaoa.py` QAOA on Qiskit + Aer · `qiskit_check.py` Aer-vs-NumPy verification · `models.py` live NVIDIA model discovery · `resources.py`
resource model · `llm_client.py` NVIDIA client · `tools.py` safe calculator · `benchmark.py` paper metrics.

## Notes
- Model IDs are auto-discovered from NVIDIA's live catalog (retired models like llama-3.3-70b return 410). Pin with `MODEL_PRO` etc. in `.env` if you prefer.
- QAOA runs on **Qiskit Aer** (ideal or depolarising-noise simulation, ≤20 qubits). For IBM hardware, reuse `build_circuit()` with `qiskit-ibm-runtime`.
- Resource quality/cost/latency values in `resources.py` are modelling assumptions: calibrate them
  with measured data before making claims in a paper.
- Never commit `.env` or `secrets.toml`.
