import json
import time
import numpy as np
from ns_ran import (
    GiuliaSimulatedEnv,
    Phase2QwenReasoner,
    NSRANOrchestrator,
    Phase0TaskRouter,
    Phase1GraphLocalizer
)

def run_data_audit():
    print("Starting Comprehensive NS-RAN Data Audit Across 6 Challenge Domains...")
    scenarios = [
        {
            "domain": "Coverage Optimization",
            "prompt": "Optimize cellular parameters to resolve severe coverage hole around cell_1 while preserving throughput.",
            "setup": lambda env: env.inject_coverage_hole(target_cell="cell_1"),
            "target_kpi": "coverage_ratio"
        },
        {
            "domain": "Inter-Cell Interference",
            "prompt": "High inter-cell interference detected. Mitigate overshooting from aggressor and boost 5th-percentile edge throughput.",
            "setup": lambda env: env.inject_inter_cell_interference(aggressor_cell="cell_1"),
            "target_kpi": "edge_tput_5th_mbps"
        },
        {
            "domain": "Outage Impact Analysis",
            "prompt": "Cellular outage detected. Analyze the outage of cell_2 and its impact on neighbor cells traffic.",
            "setup": lambda env: env.inject_outage_fault(failed_cell="cell_2"),
            "target_kpi": "diagnostic_accuracy"
        },
        {
            "domain": "Fault Diagnosis",
            "prompt": "Diagnose root cause: Why is cell_3 experiencing high PRB overload and severe packet drops?",
            "setup": lambda env: env.cells["cell_3"].update({"prb_load": 0.96}),
            "target_kpi": "diagnostic_accuracy"
        },
        {
            "domain": "Energy Management",
            "prompt": "Maximize energy saving by shutting down underutilized carriers without violating coverage SLA.",
            "setup": lambda env: [env.cells[c].update({"prb_load": 0.10}) for c in ["cell_8", "cell_9"]],
            "target_kpi": "total_power_kw"
        },
        {
            "domain": "Radio Configuration",
            "prompt": "Reconfigure antenna tilt and power for cell cluster around cell_4 to optimize joint median throughput and edge satisfaction.",
            "setup": lambda env: env.cells["cell_4"].update({"tilt": 12.0, "tx_power": 40.0}),
            "target_kpi": "median_tput_mbps"
        }
    ]

    audit_results = []
    reasoner = Phase2QwenReasoner(base_url="http://localhost:8000/v1")

    for sc in scenarios:
        env = GiuliaSimulatedEnv(n_cells=9, n_ues=200, seed=42)
        sc["setup"](env)
        init_state = env.get_initial_state()
        init_metrics = init_state.summary_metrics

        orchestrator = NSRANOrchestrator(env, reasoner)
        t_start = time.perf_counter()
        res = orchestrator.run_pipeline(sc["prompt"])
        t_elapsed = time.perf_counter() - t_start

        entry = {
            "domain": sc["domain"],
            "task_mode": res.get("task_mode"),
            "simulations_used": res.get("simulations_used"),
            "runtime_seconds": round(t_elapsed, 3),
            "initial_metrics": init_metrics,
            "final_metrics": res.get("final_metrics") if res.get("task_mode") == "CONFIG_OPTIMIZATION" else None,
            "utility_gain": res.get("utility_gain", 0.0),
            "root_cause_category": res.get("root_cause_category"),
            "culprit_cells": res.get("culprit_cells"),
            "applied_hypothesis": res.get("best_hypothesis"),
            "history": res.get("experiment_history", [])
        }
        audit_results.append(entry)
        print(f"[{sc['domain']}] Mode: {entry['task_mode']} | Sims: {entry['simulations_used']} | Runtime: {entry['runtime_seconds']}s")

    with open("audit_results.json", "w", encoding="utf-8") as f:
        json.dump(audit_results, f, indent=2)
    print("Audit completed! Results saved to audit_results.json.")

if __name__ == "__main__":
    run_data_audit()
