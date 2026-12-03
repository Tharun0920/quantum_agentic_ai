"""Streamlit front-end: Quantum Agentic AI (LLM agent + QAOA orchestration, NVIDIA NIM backend)."""
import os

import pandas as pd
import streamlit as st

import config
import models as model_registry
from agent import QuantumAgent, Settings, plan_to_rows
from benchmark import run_benchmark, summarise
from llm_client import LLMError, NvidiaLLM
from qiskit_qaoa import aer_status
from quantum_optimizer import Weights
from resources import RESOURCES

st.set_page_config(page_title="Quantum Agentic AI", page_icon="⚛️", layout="wide")


def get_api_key() -> str:
    key = os.getenv("NVIDIA_API_KEY", "")
    try:
        key = key or st.secrets.get("NVIDIA_API_KEY", "")
    except Exception:
        pass
    return key


# ------------------------------------------------------------------ sidebar
st.sidebar.title("⚛️ Quantum Agentic AI")
mode = st.sidebar.radio("Mode", ["Chat", "Benchmark"], horizontal=True)
api_key = get_api_key() or st.sidebar.text_input("NVIDIA API key", type="password", placeholder="nvapi-...")

st.sidebar.subheader("Orchestration")
budget = st.sidebar.slider("Cost budget (units)", 1, config.MAX_BUDGET, 8,
                           help="Total cost across sub-tasks. Fast LLM=1, Code LLM=3, Large LLM=4, Calculator=0.")
solver = st.sidebar.selectbox("Solver", ["qaoa", "sa", "greedy", "exact"], format_func=lambda s: {
    "qaoa": "QAOA (quantum, simulated)", "sa": "Simulated annealing",
    "greedy": "Greedy + repair", "exact": "Exact (brute force)"}[s])
layers = st.sidebar.slider("QAOA depth p", 1, 4, 2)
_aer_ok, _aer_info = aer_status()
backend = st.sidebar.radio("Quantum backend", ["aer", "numpy"], horizontal=True,
                           format_func=lambda b: "Qiskit Aer" if b == "aer" else "NumPy",
                           index=0 if _aer_ok else 1)
(st.sidebar.success if _aer_ok else st.sidebar.error)(_aer_info if _aer_ok else "Qiskit not installed: pip install qiskit qiskit-aer")
noise = st.sidebar.slider("Gate noise (2-qubit depolarising)", 0.0, 0.05, 0.0, 0.005,
                          help="0 = ideal simulation. >0 = noisy NISQ-style simulation (Aer NoiseModel).") if backend == "aer" else 0.0
with st.sidebar.expander("Objective weights"):
    wq = st.slider("Quality weight", 0.0, 2.0, 1.0, 0.05)
    wl = st.slider("Latency weight", 0.0, 1.0, 0.15, 0.05)
    wc = st.slider("Cost weight", 0.0, 1.0, 0.10, 0.05)
    lb = st.slider("Budget penalty λ_B", 0.05, 1.0, 0.25, 0.05)
settings = Settings(budget=budget, solver=solver, layers=layers, backend=backend, noise=noise,
                    weights=Weights(w_quality=wq, w_latency=wl, w_cost=wc, lam_budget=lb))

with st.sidebar.expander("Resources"):
    for r in RESOURCES.values():
        mid = st.session_state.get("models", {}).get(r.key) if r.kind == "model" else None
        st.caption(f"**{r.label}** — cost {r.cost}, latency {r.latency}" + (f"  \n`{mid}`" if mid else ""))
if st.sidebar.button("Clear chat"):
    st.session_state.messages = []
    st.rerun()


# ------------------------------------------------------------------ helpers
def render_report(rep: dict):
    st.markdown("**Quantum orchestration plan**")
    st.dataframe(pd.DataFrame(rep["rows"]), hide_index=True, use_container_width=True)
    for n in rep["notes"]:
        st.warning(n)
    st.markdown("**Solver comparison** (lower objective is better)")
    st.dataframe(pd.DataFrame(rep["comparison"]), hide_index=True, use_container_width=True)
    q = rep.get("qaoa")
    if q:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Qubits", q["qubits"])
        c2.metric("Feasible shots", f"{q['feasible_shot_fraction']:.0%}")
        c3.metric("Expected energy", f"{q['expected_energy']:.3f}")
        c4.metric("Circuit depth", q.get("depth", "–"))
        if q.get("backend") == "qiskit-aer":
            st.caption(f"Executed on Qiskit Aer · noise = {q['noise']:.3f} · gates: {q['gate_counts']}")
            with st.expander("QAOA circuit (p=1, compact form)"):
                st.code(q["circuit_text"], language=None)
        left, right = st.columns(2)
        left.caption("QAOA optimiser convergence (energy per evaluation)")
        left.line_chart(pd.Series(q["history"], name="energy"))
        right.caption("Most probable measured bitstrings")
        right.bar_chart(pd.DataFrame(q["top_states"], columns=["bitstring", "probability"]).set_index("bitstring"))
    if rep.get("executed"):
        st.caption("Executed: " + ", ".join(f"task {e['task']} → {RESOURCES[e['resource']].label}"
                                            + (" (fallback)" if e["fallback"] else "") for e in rep["executed"]))


def build_report(plan) -> dict:
    comp = [{"Solver": r.name, "Objective": round(r.objective, 4), "Cost": r.cost,
             "Mean quality": round(r.mean_quality, 3), "Feasible": r.feasible,
             "Time (s)": round(r.runtime, 3)} for r in plan.results.values()]
    q = plan.results.get("qaoa")
    return {"rows": plan_to_rows(plan), "notes": plan.notes, "comparison": comp,
            "qaoa": q.extra if q else None, "executed": plan.executed}


# ------------------------------------------------------------------ chat mode
if mode == "Chat":
    st.title("Quantum Agentic AI")
    st.caption("A general-purpose LLM assistant whose sub-task routing is optimised with QAOA (QUBO) · NVIDIA NIM")
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("report"):
                with st.expander("⚛️ Quantum orchestration report"):
                    render_report(m["report"])

    prompt = st.chat_input("Ask anything — coding, maths, research, writing…")
    if prompt:
        if not api_key:
            st.error("Enter your NVIDIA API key in the sidebar (or set NVIDIA_API_KEY).")
            st.stop()
        history = list(st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            try:
                llm = NvidiaLLM(api_key)
                if st.session_state.get("models_key") != api_key:   # discover live models once per key
                    st.session_state.models = model_registry.resolve(llm.list_models())
                    st.session_state.models_key = api_key
                agent = QuantumAgent(llm, st.session_state.models)
                with st.status("Planning and optimising with QAOA…", expanded=False) as status:
                    plan = agent.plan(prompt, history, settings)
                    status.update(label=f"Plan ready: {len(plan.tasks)} sub-task(s), "
                                        f"{plan.problem.n_qubits} qubits, solver = {plan.chosen.name}", state="complete")
                answer = st.write_stream(agent.stream_answer(plan, history))
                report = build_report(plan)
                with st.expander("⚛️ Quantum orchestration report"):
                    render_report(report)
                st.session_state.messages.append({"role": "assistant", "content": answer, "report": report})
            except LLMError as exc:
                st.error(str(exc))
            except Exception as exc:  # keep the UI alive on unexpected errors
                st.error(f"Unexpected error: {exc}")

# ------------------------------------------------------------------ benchmark mode
else:
    st.title("Offline benchmark (no API key needed)")
    st.caption("Random orchestration instances; compares QAOA with classical baselines against the exact optimum.")
    c1, c2, c3 = st.columns(3)
    trials = c1.number_input("Trials", 5, 200, 20, 5)
    n_tasks = c2.number_input("Sub-tasks per instance", 2, config.MAX_SUBTASKS, 4)
    seed = c3.number_input("Seed", 0, 10_000, 0)
    if st.button("Run benchmark", type="primary"):
        bar = st.progress(0.0)
        df = run_benchmark(int(trials), int(n_tasks), layers=layers, seed=int(seed),
                           weights=settings.weights, progress=bar.progress, backend=backend, noise=noise)
        st.session_state.bench = df
    if "bench" in st.session_state:
        df = st.session_state.bench
        st.subheader("Summary")
        st.dataframe(summarise(df), hide_index=True, use_container_width=True)
        st.bar_chart(summarise(df).set_index("solver")["mean_approx_ratio"])
        st.download_button("Download raw results (CSV)", df.to_csv(index=False), "benchmark_results.csv", "text/csv")
        with st.expander("Raw results"):
            st.dataframe(df, use_container_width=True)
