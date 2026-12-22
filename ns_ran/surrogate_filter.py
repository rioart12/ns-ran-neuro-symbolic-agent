from dataclasses import dataclass
from typing import Dict, List, Any, Optional
import numpy as np

@dataclass
class CandidateAction:
    hypothesis_id: str
    cell_id: str
    params_delta: Dict[str, float]
    predicted_delta_u: float = 0.0
    predicted_edge_gain_pct: float = 0.0
    predicted_cov_delta_pct: float = 0.0
    passed_guardrail: bool = True
    reject_reason: str = ""

class DynamicPhysicsSurrogate:
    """Evaluates candidate radio configurations using domain-adaptive utility weights."""

    WEIGHT_PROFILES: Dict[str, Dict[str, float]] = {
        "INTER_CELL_INTERFERENCE": {
            "w_med": 0.25,
            "w_edge": 0.50,
            "w_sinr": 0.15,
            "w_energy": 0.10,
        },
        "COVERAGE_HOLE": {
            "w_med": 0.25,
            "w_edge": 0.50,
            "w_sinr": 0.15,
            "w_energy": 0.10,
        },
        "ENERGY_MANAGEMENT": {
            "w_med": 0.20,
            "w_edge": 0.25,
            "w_sinr": 0.10,
            "w_energy": 0.45,
        },
        "RADIO_CONFIGURATION": {
            "w_med": 0.35,
            "w_edge": 0.35,
            "w_sinr": 0.15,
            "w_energy": 0.15,
        },
        "DEFAULT": {
            "w_med": 0.40,
            "w_edge": 0.30,
            "w_sinr": 0.15,
            "w_energy": 0.15,
        },
    }

    def __init__(self, max_cov_drop_pct: float = -2.0):
        self.max_cov_drop_pct = max_cov_drop_pct

    def get_weights(self, problem_domain: str) -> Dict[str, float]:
        norm_domain = problem_domain.upper().replace(" ", "_")
        return self.WEIGHT_PROFILES.get(
            norm_domain, self.WEIGHT_PROFILES["DEFAULT"]
        )

    def compute_actual_utility_delta(
        self,
        baseline: Dict[str, float],
        current: Dict[str, float],
        problem_domain: str,
    ) -> float:
        w = self.get_weights(problem_domain)

        med_gain = (current.get("median_tput_mbps", 0.0) - baseline.get("median_tput_mbps", 0.0)) / max(
            baseline.get("median_tput_mbps", 1.0), 1e-3
        )
        edge_gain = (current.get("edge_tput_5th_mbps", current.get("edge_tput_mbps", 0.0)) -
                     baseline.get("edge_tput_5th_mbps", baseline.get("edge_tput_mbps", 0.0))) / max(
            baseline.get("edge_tput_5th_mbps", baseline.get("edge_tput_mbps", 0.5)), 1e-3
        )
        sinr_gain = (current.get("mean_sinr_db", 0.0) - baseline.get("mean_sinr_db", 0.0)) / 20.0
        energy_saving = (baseline.get("total_power_kw", 0.0) - current.get("total_power_kw", 0.0)) / max(
            baseline.get("total_power_kw", 0.1), 1e-3
        )

        return float(
            w["w_med"] * med_gain
            + w["w_edge"] * edge_gain
            + w["w_sinr"] * sinr_gain
            + w["w_energy"] * energy_saving
        )

    def evaluate_and_rank(
        self,
        candidates: List[CandidateAction],
        cell_telemetry: Dict[str, Any],
        problem_domain: str,
    ) -> List[CandidateAction]:
        norm_domain = problem_domain.upper().replace(" ", "_")
        w = self.get_weights(norm_domain)
        ranked: List[CandidateAction] = []

        for cand in candidates:
            c_info = cell_telemetry.get(cand.cell_id, {})
            cur_tilt = float(c_info.get("tilt", c_info.get("antenna_tilt_deg", 6.0)))
            cur_tx = float(c_info.get("tx_power", c_info.get("tx_power_dbm", 43.0)))

            d_tx = float(cand.params_delta.get("tx_power_delta_db", 0.0))
            d_tilt = float(cand.params_delta.get("tilt_delta_deg", 0.0))
            carrier_sleep = bool(cand.params_delta.get("carrier_shutdown", False))

            new_tx = cur_tx + d_tx
            new_tilt = cur_tilt + d_tilt

            if not (20.0 <= new_tx <= 52.0) or not (-2.0 <= new_tilt <= 18.0):
                cand.passed_guardrail = False
                cand.reject_reason = "Out of hardware physical bounds"
                continue

            if norm_domain in ["INTER_CELL_INTERFERENCE", "INTERFERENCE"]:
                # Downtilt reduces neighbor cell-edge interference without starving serving UEs
                est_edge_gain = (0.018 * max(d_tilt, 0.0)) + (0.006 * max(-d_tx, 0.0))
                est_med_gain = (0.008 * max(d_tilt, 0.0)) + (0.003 * max(-d_tx, 0.0))
                est_sinr_gain = (0.012 * max(d_tilt, 0.0)) + (0.007 * max(-d_tx, 0.0))
                est_cov_delta = -0.25 * max(-d_tx - 3.0, 0.0) - 0.15 * max(d_tilt - 4.0, 0.0)
            elif norm_domain in ["COVERAGE_HOLE", "COVERAGE"]:
                # Uptilt (negative d_tilt) + Tx boost restores cell footprint
                est_edge_gain = (0.016 * max(-d_tilt, 0.0)) + (0.014 * max(d_tx, 0.0))
                est_med_gain = (0.007 * max(-d_tilt, 0.0)) + (0.009 * max(d_tx, 0.0))
                est_sinr_gain = 0.008 * max(d_tx, 0.0)
                est_cov_delta = 0.40 * max(d_tx, 0.0) + 0.30 * max(-d_tilt, 0.0)
            elif norm_domain in ["ENERGY_MANAGEMENT", "ENERGY_INEFFICIENCY", "ENERGY"]:
                est_edge_gain = -0.015 if carrier_sleep else (0.004 * d_tx)
                est_med_gain = -0.025 if carrier_sleep else (0.005 * d_tx)
                est_sinr_gain = 0.005 if carrier_sleep else (0.003 * d_tx)
                est_cov_delta = -0.80 if carrier_sleep else (0.20 * d_tx)
            else:
                est_edge_gain = 0.008 * max(-d_tilt, 0.0) + 0.006 * d_tx
                est_med_gain = 0.008 * d_tx + 0.004 * max(d_tilt, 0.0)
                est_sinr_gain = 0.006 * max(d_tilt, 0.0) + 0.004 * d_tx
                est_cov_delta = -0.80 if carrier_sleep else (0.20 * d_tx)

            est_energy_saving = 0.105 if carrier_sleep else (-0.012 * d_tx)

            if est_cov_delta < self.max_cov_drop_pct:
                cand.passed_guardrail = False
                cand.reject_reason = f"Predicted coverage drop {est_cov_delta:.2f}% violates SLA"
                continue

            cand.predicted_edge_gain_pct = est_edge_gain * 100.0
            cand.predicted_cov_delta_pct = est_cov_delta
            cand.predicted_delta_u = float(
                w["w_med"] * est_med_gain
                + w["w_edge"] * est_edge_gain
                + w["w_sinr"] * est_sinr_gain
                + w["w_energy"] * est_energy_saving
            )
            ranked.append(cand)

        ranked.sort(key=lambda x: x.predicted_delta_u, reverse=True)
        return ranked
