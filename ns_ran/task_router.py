from typing import Dict
from .schemas import TaskSpec

class Phase0TaskRouter:
    """Classifies RAN tasks and assigns multi-objective budget profiles."""

    @staticmethod
    def analyze_task(task_prompt: str) -> TaskSpec:
        prompt_lower = task_prompt.lower()
        is_analytical = any(k in prompt_lower for k in [
            "why", "identify the cause", "diagnose", "what is the impact",
            "which cell failed", "explain", "analyze the outage", "root cause"
        ]) and not any(k in prompt_lower for k in [
            "optimize", "configure", "find a configuration", "adjust", "maximize", "minimize", "solve"
        ])

        if is_analytical:
            return TaskSpec(
                task_mode="ANALYTICAL_DIAGNOSIS",
                max_sim_budget=1,
                weights={"tput_50": 0.30, "tput_5": 0.40, "coverage": 0.30, "energy_saving": 0.00},
                constraints={"min_coverage": 0.95}
            )

        # Bobot dinamis multi-objektif berdasarkan kata kunci soal
        weights = {"tput_50": 0.35, "tput_5": 0.35, "coverage": 0.25, "energy_saving": 0.05}
        if "energy" in prompt_lower or "power consumption" in prompt_lower or "shutdown" in prompt_lower or "green" in prompt_lower:
            weights = {"tput_50": 0.20, "tput_5": 0.25, "coverage": 0.25, "energy_saving": 0.30}
        elif "coverage" in prompt_lower or "hole" in prompt_lower or "weak signal" in prompt_lower:
            weights = {"tput_50": 0.20, "tput_5": 0.35, "coverage": 0.45, "energy_saving": 0.00}
        elif "edge" in prompt_lower or "5th percentile" in prompt_lower or "fairness" in prompt_lower:
            weights = {"tput_50": 0.25, "tput_5": 0.50, "coverage": 0.20, "energy_saving": 0.05}

        return TaskSpec(
            task_mode="CONFIG_OPTIMIZATION",
            max_sim_budget=3,
            weights=weights,
            constraints={"min_coverage_drop_allowed": 0.02}
        )
