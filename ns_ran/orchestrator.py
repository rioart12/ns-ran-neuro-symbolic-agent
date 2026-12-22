import json
from typing import Dict, List, Optional, Any, Set
from .schemas import (
    NetworkState,
    CandidateHypothesis,
    ExperimentRecord,
    TaskSpec,
    CellAction
)
from .task_router import Phase0TaskRouter
from .graph_localizer import Phase1GraphLocalizer
from .qwen_reasoner import Phase2QwenReasoner
from .physics_surrogate import Phase3PhysicsSurrogate
from .surrogate_filter import DynamicPhysicsSurrogate, CandidateAction

class NSRANOrchestrator:
    """Manages the 6-Phase Neuro-Symbolic loop with Dynamic Early Stopping."""

    DOMAIN_SUFFICIENCY_THRESHOLDS: Dict[str, float] = {
        "INTER_CELL_INTERFERENCE": 0.0080,
        "ENERGY_MANAGEMENT": 0.0080,
        "COVERAGE_HOLE": 0.0045,
        "RADIO_CONFIGURATION": 0.0040,
        "DEFAULT": 0.0060,
    }

    def __init__(
        self,
        giulia_env: Any,
        qwen_reasoner: Phase2QwenReasoner,
        max_budget: int = 3,
        min_marginal_gain_ratio: float = 0.15,
        max_cov_drop_pct: float = -2.0,
    ):
        self.env = giulia_env
        self.reasoner = qwen_reasoner
        self.max_budget = max_budget
        self.min_marginal_gain_ratio = min_marginal_gain_ratio
        self.max_cov_drop_pct = max_cov_drop_pct
        self.surrogate_filter = DynamicPhysicsSurrogate(max_cov_drop_pct=max_cov_drop_pct)
        self.visited_signatures: Set[str] = set()
        self.memory: List[ExperimentRecord] = []

    @staticmethod
    def _action_signature(hypothesis: CandidateHypothesis) -> str:
        dump = [a.model_dump(exclude_none=True) for a in hypothesis.actions]
        return json.dumps(dump, sort_keys=True)

    def _should_stop_before_simulation(
        self,
        predicted_u: float,
        best_actual_u: float,
    ) -> bool:
        if best_actual_u <= 0.0:
            return False

        marginal_improvement = predicted_u - best_actual_u
        relative_gain = marginal_improvement / max(best_actual_u, 1e-6)
        return relative_gain < self.min_marginal_gain_ratio

    def run_pipeline(self, task_prompt: str) -> Dict[str, Any]:
        self.memory.clear()
        self.visited_signatures.clear()

        task_spec: TaskSpec = Phase0TaskRouter.analyze_task(task_prompt)
        max_budget = min(self.max_budget, task_spec.max_sim_budget)

        current_state: NetworkState = self.env.get_initial_state()
        baseline_metrics = current_state.summary_metrics
        best_state: NetworkState = current_state
        best_utility: float = 0.0
        best_hypothesis: Optional[CandidateHypothesis] = None
        stop_reason = "MAX_BUDGET_REACHED"

        problem_domain = self._resolve_problem_domain(task_prompt, baseline_metrics)
        target_threshold = self.DOMAIN_SUFFICIENCY_THRESHOLDS.get(
            problem_domain, self.DOMAIN_SUFFICIENCY_THRESHOLDS["DEFAULT"]
        )

        sim_calls_used = 0

        for _ in range(max_budget):
            subgraph_info = Phase1GraphLocalizer.localize_cluster(current_state, top_k_cells=5)

            phase2_out = self.reasoner.generate_hypotheses(
                task_prompt=task_prompt,
                global_metrics=current_state.summary_metrics,
                subgraph_data=subgraph_info,
                memory_records=self.memory
            )

            # Return analytical diagnosis immediately with zero simulation consumption
            if task_spec.task_mode == "ANALYTICAL_DIAGNOSIS" or not phase2_out.candidate_hypotheses:
                return {
                    "task_mode": "ANALYTICAL_DIAGNOSIS",
                    "problem_domain": problem_domain,
                    "simulations_used": 0,
                    "stop_reason": "ANALYTICAL_DIAGNOSIS_ZERO_SIM",
                    "root_cause_category": phase2_out.root_cause_category,
                    "culprit_cells": phase2_out.culprit_cells,
                    "final_answer": phase2_out.causal_diagnosis_summary,
                    "cluster_analyzed": subgraph_info["target_cluster_cells"]
                }

            # Filter unvisited candidate actions to prevent duplicate evaluations
            novel_candidates = [
                cand for cand in phase2_out.candidate_hypotheses
                if self._action_signature(cand) not in self.visited_signatures
            ]
            candidates_to_screen = novel_candidates if novel_candidates else phase2_out.candidate_hypotheses

            weights = self.surrogate_filter.get_weights(problem_domain)
            weights_mapped = {
                "tput_50": weights["w_med"],
                "tput_5": weights["w_edge"],
                "coverage": 0.25,
                "energy_saving": weights["w_energy"]
            }

            selected_hypothesis, est_surrogate_score = Phase3PhysicsSurrogate.evaluate_and_select_best(
                state=current_state,
                candidates=candidates_to_screen,
                weights=weights_mapped,
                problem_domain=problem_domain
            )

            sig = self._action_signature(selected_hypothesis)
            if sig in self.visited_signatures and novel_candidates:
                break

            # Pre-simulation gate: abort if predicted marginal gain is below threshold
            if sim_calls_used >= 1 and self._should_stop_before_simulation(est_surrogate_score, best_utility):
                stop_reason = "EARLY_STOP_DIMINISHING_MARGINAL_GAIN"
                break

            self.visited_signatures.add(sig)
            sim_calls_used += 1

            metrics_before = current_state.summary_metrics
            next_state: NetworkState = self.env.run_simulation(selected_hypothesis.actions)
            metrics_after = next_state.summary_metrics

            cov_drop = (metrics_after["coverage_ratio"] - baseline_metrics["coverage_ratio"]) * 100.0
            sla_ok = cov_drop >= self.max_cov_drop_pct

            real_utility = self.surrogate_filter.compute_actual_utility_delta(
                baseline=baseline_metrics,
                current=metrics_after,
                problem_domain=problem_domain
            )

            reflection = (
                f"Iter {sim_calls_used} ({selected_hypothesis.hypothesis_id}) -> "
                f"Delta Median Tput: {metrics_after['median_tput_mbps'] - metrics_before['median_tput_mbps']:+.2f} Mbps, "
                f"Delta 5th-Edge Tput: {metrics_after['edge_tput_5th_mbps'] - metrics_before['edge_tput_5th_mbps']:+.2f} Mbps, "
                f"Delta Power: {metrics_after['total_power_kw'] - metrics_before['total_power_kw']:+.2f} kW."
            )
            if not sla_ok:
                reflection += " [GUARDRAIL VIOLATED: Automatic Rollback to Best State]"

            self.memory.append(ExperimentRecord(
                iteration=sim_calls_used,
                applied_hypothesis=selected_hypothesis,
                metrics_before=metrics_before,
                metrics_after=metrics_after,
                utility_score=real_utility,
                constraint_violated=not sla_ok,
                reflection_note=reflection
            ))

            # Pareto elitism: preserve best configuration and revert on failure
            if sla_ok and real_utility > best_utility:
                best_utility = real_utility
                best_state = next_state
                best_hypothesis = selected_hypothesis
                current_state = next_state
            else:
                current_state = best_state

            # Post-verification gate: stop immediately if target utility is satisfied
            if sla_ok and best_utility >= target_threshold:
                stop_reason = "EARLY_STOP_TARGET_UTILITY_REACHED"
                break

        return {
            "task_mode": "CONFIG_OPTIMIZATION",
            "problem_domain": problem_domain,
            "simulations_used": sim_calls_used,
            "stop_reason": stop_reason,
            "best_hypothesis": best_hypothesis.model_dump() if best_hypothesis else None,
            "initial_metrics": baseline_metrics,
            "final_metrics": best_state.summary_metrics,
            "utility_gain": round(best_utility, 5),
            "experiment_history": [m.reflection_note for m in self.memory]
        }

    @staticmethod
    def _resolve_problem_domain(task_prompt: str, metrics: Dict[str, float]) -> str:
        prompt_lower = task_prompt.lower()
        if any(w in prompt_lower for w in ["interference", "aggressor", "overshooting"]):
            return "INTER_CELL_INTERFERENCE"
        if any(w in prompt_lower for w in ["coverage", "hole", "weak signal"]):
            return "COVERAGE_HOLE"
        if any(w in prompt_lower for w in ["energy", "power consumption", "shutdown", "green"]):
            return "ENERGY_MANAGEMENT"
        if any(w in prompt_lower for w in ["radio config", "joint", "tilt and power", "reconfigure"]):
            return "RADIO_CONFIGURATION"
        if metrics.get("coverage_ratio", 1.0) < 0.95:
            return "COVERAGE_HOLE"
        if metrics.get("mean_sinr_db", 10.0) < 6.0:
            return "INTER_CELL_INTERFERENCE"
        return "DEFAULT"
