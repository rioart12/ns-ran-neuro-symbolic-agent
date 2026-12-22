from typing import Dict, List, Tuple, Optional
import numpy as np
from .schemas import NetworkState, CandidateHypothesis, CellAction
from .surrogate_filter import DynamicPhysicsSurrogate

class Phase3PhysicsSurrogate:
    """Pre-screens candidate hypotheses locally using 3GPP link-budget approximations."""

    @staticmethod
    def evaluate_and_select_best(
        state: NetworkState,
        candidates: List[CandidateHypothesis],
        weights: Optional[Dict[str, float]] = None,
        problem_domain: str = "DEFAULT",
        generate_micro_variations: bool = True
    ) -> Tuple[CandidateHypothesis, float]:
        if not candidates:
            raise ValueError("Candidate hypothesis list cannot be empty.")

        all_candidates = list(candidates)

        if generate_micro_variations and len(candidates) > 0:
            all_candidates.extend(Phase3PhysicsSurrogate._generate_micro_perturbations(candidates[:3], problem_domain))

        best_candidate: Optional[CandidateHypothesis] = None
        best_score: float = -1e9
        thermal_noise_mw = 10 ** (-104.0 / 10.0)

        # Pull domain-adaptive weights if not explicitly passed
        if weights is None:
            surr = DynamicPhysicsSurrogate()
            w_prof = surr.get_weights(problem_domain)
            weights = {
                "tput_50": w_prof["w_med"],
                "tput_5": w_prof["w_edge"],
                "coverage": 0.25,
                "energy_saving": w_prof["w_energy"]
            }

        orig_coverage = state.summary_metrics["coverage_ratio"]
        orig_tput_50 = max(1.0, state.summary_metrics["median_tput_mbps"])
        orig_tput_5 = max(0.5, state.summary_metrics["edge_tput_5th_mbps"])
        orig_power_kw = max(0.1, state.summary_metrics["total_power_kw"])

        for cand in all_candidates:
            sim_rsrp_dbm = state.ue_rsrp_matrix.copy()
            sim_cells = {cid: dict(c_data) for cid, c_data in state.cells.items()}
            guardrail_violated = False

            for act in cand.actions:
                if act.cell_id not in sim_cells:
                    continue
                c_idx = state.cell_ids.index(act.cell_id)
                orig_cell = state.cells[act.cell_id]

                if act.carrier_active is False:
                    sim_rsrp_dbm[:, c_idx] = -150.0
                    sim_cells[act.cell_id]["power_w"] = orig_cell.get("idle_sleep_w", 15.0)
                    sim_cells[act.cell_id]["active"] = 0
                    continue

                delta_p_db = 0.0
                if act.tx_power_dbm is not None:
                    clamped_p = max(20.0, min(52.0, act.tx_power_dbm))
                    delta_p_db = clamped_p - orig_cell.get("tx_power", 46.0)
                    power_ratio = 10 ** (delta_p_db / 10.0)
                    sim_cells[act.cell_id]["power_w"] = orig_cell.get("power_w", 300.0) * (0.4 + 0.6 * power_ratio)

                delta_tilt_gain_db = 0.0
                if act.electrical_tilt_deg is not None:
                    clamped_tilt = max(-2.0, min(18.0, act.electrical_tilt_deg))
                    delta_tilt = clamped_tilt - orig_cell.get("tilt", 6.0)
                    delta_tilt_gain_db = -0.45 * delta_tilt

                sim_rsrp_dbm[:, c_idx] += (delta_p_db + delta_tilt_gain_db)

            sim_rsrp_mw = 10 ** (sim_rsrp_dbm / 10.0)
            max_rsrp_dbm = np.max(sim_rsrp_dbm, axis=1)
            serving_indices = np.argmax(sim_rsrp_mw, axis=1)

            new_coverage = float(np.mean(max_rsrp_dbm >= -110.0))
            if new_coverage < orig_coverage - 0.02:
                guardrail_violated = True

            total_rx_mw = np.sum(sim_rsrp_mw, axis=1)
            signal_mw = sim_rsrp_mw[np.arange(len(serving_indices)), serving_indices]

            # Model 3GPP inter-cell interference reduction from antenna downtilt
            interference_attenuation = 0.65
            if problem_domain == "INTER_CELL_INTERFERENCE":
                interference_attenuation = 0.55

            interference_mw = np.maximum(1e-15, (total_rx_mw - signal_mw) * interference_attenuation + thermal_noise_mw)
            est_sinr_linear = signal_mw / interference_mw

            est_spectral_eff = np.log2(1.0 + est_sinr_linear)
            counts_per_cell = np.bincount(serving_indices, minlength=len(state.cell_ids))
            ue_cell_counts = np.maximum(1, counts_per_cell[serving_indices])
            est_tput_mbps = (20.0 * est_spectral_eff) / ue_cell_counts

            tput_50_gain = (float(np.percentile(est_tput_mbps, 50)) - orig_tput_50) / orig_tput_50
            tput_5_gain = (float(np.percentile(est_tput_mbps, 5)) - orig_tput_5) / orig_tput_5
            cov_gain = new_coverage - orig_coverage
            new_power_kw = sum(c.get("power_w", 0.0) for c in sim_cells.values()) / 1000.0
            energy_saving = (orig_power_kw - new_power_kw) / orig_power_kw

            score = (
                weights.get("tput_50", 0.35) * tput_50_gain +
                weights.get("tput_5", 0.35) * tput_5_gain +
                weights.get("coverage", 0.25) * (cov_gain * 5.0) +
                weights.get("energy_saving", 0.05) * energy_saving
            )

            if guardrail_violated:
                score -= 10.0

            if score > best_score or best_candidate is None:
                best_score = score
                best_candidate = cand

        return best_candidate, float(best_score)

    @staticmethod
    def _generate_micro_perturbations(
        base_hypotheses: List[CandidateHypothesis],
        problem_domain: str
    ) -> List[CandidateHypothesis]:
        perturbations = []
        domain_shifts = [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)]

        if problem_domain in ["COVERAGE_HOLE", "COVERAGE"]:
            domain_shifts.extend([(2.0, -2.0), (3.0, -3.0), (1.0, -2.0)])
        elif problem_domain in ["INTER_CELL_INTERFERENCE", "INTERFERENCE"]:
            domain_shifts.extend([(-2.0, 2.0), (-1.0, 2.0), (0.0, 3.0)])

        for cand in base_hypotheses:
            for p_delta, t_delta in domain_shifts:
                perturbed_actions = []
                for act in cand.actions:
                    new_p = act.tx_power_dbm + p_delta if act.tx_power_dbm is not None else None
                    new_t = act.electrical_tilt_deg + t_delta if act.electrical_tilt_deg is not None else None
                    perturbed_actions.append(CellAction(
                        cell_id=act.cell_id,
                        tx_power_dbm=new_p,
                        electrical_tilt_deg=new_t,
                        azimuth_deg=act.azimuth_deg,
                        carrier_active=act.carrier_active
                    ))
                perturbations.append(CandidateHypothesis(
                    hypothesis_id=f"{cand.hypothesis_id}_micro_p{int(p_delta):+d}_t{int(t_delta):+d}",
                    rationale=f"Micro perturbation ({p_delta:+}dB, {t_delta:+}deg)",
                    actions=perturbed_actions,
                    expected_impact=cand.expected_impact
                ))
        return perturbations
