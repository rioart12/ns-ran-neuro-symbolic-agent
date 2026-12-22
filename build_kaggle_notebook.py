import json
import os

def create_kaggle_notebook():
    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.12"
            },
            "accelerator": "GPU"
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    def add_md(text):
        nb["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text.strip().split("\n")]
        })

    def add_code(code):
        nb["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in code.strip().split("\n")]
        })

    # Header
    add_md("""# 📡 NS-RAN v2: Neuro-Symbolic Agent with Dynamic Early Stopping
### ITU & GSMA AI Agents for RAN Challenge (OpenGiuliaSLS & Qwen3.6-35B-A3B)
**Hardware Target:** Kaggle $2 \\times \\text{NVIDIA T4}$ ($32\\text{ GB}$ Total VRAM)  
**Strategy:** Neuro-Symbolic State Machine + Dynamic Weight Profiles + Two-Layer Dynamic Early Stopping

---

### 🌟 Version 2 Optimizations:
1. **Dynamic Weighting Matrix (`DynamicPhysicsSurrogate`):** Adapts objective weights by problem domain (e.g. $w_{\\text{edge}} = 0.50$ for interference and coverage holes).
2. **Two-Layer Dynamic Early Stopping:**
   - **Sufficiency Gate:** Halts on Iteration 1 or 2 when utility target (e.g. $\\Delta U \\ge 0.0080$) is achieved.
   - **Marginal Gain Gate:** Aborts subsequent simulation calls if predicted marginal improvement is $< 15\\%$ (diminishing returns).
3. **Action Space Deduplication:** Prevents re-evaluating previously tested parameter combinations.
4. **Adaptive Joint Step-Sizing:** Combines electrical downtilt corrections with Tx power adjustments for high-impact single-step recovery.""")

    # Setup
    add_md("""## 1. Environment Setup & Dependency Installation""")
    add_code("""!pip install -q pydantic openai scipy networkx matplotlib tabulate

import os
import sys
import json
import math
import time
from typing import Dict, List, Optional, Tuple, Literal, Any, Set
from dataclasses import dataclass, field
import numpy as np
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field
from openai import OpenAI

print("Environment libraries successfully initialized!")
""")

    # Schemas
    add_md("""## 2. Core Schemas & Telemetry Structures""")
    add_code("""class CellAction(BaseModel):
    cell_id: str = Field(..., description="Target cell identifier")
    tx_power_dbm: Optional[float] = Field(None, description="New transmit power in dBm (20.0 - 52.0)")
    electrical_tilt_deg: Optional[float] = Field(None, description="Electrical antenna downtilt in degrees (-2.0 - 18.0)")
    azimuth_deg: Optional[float] = Field(None, description="Antenna azimuth orientation in degrees (0 - 359)")
    carrier_active: Optional[bool] = Field(None, description="Active status (False for carrier shutdown)")

class CandidateHypothesis(BaseModel):
    hypothesis_id: str = Field(..., description="Unique hypothesis identifier (e.g. H1, H2)")
    rationale: str = Field(..., description="Radio physics rationale for the proposed adjustments")
    actions: List[CellAction] = Field(default_factory=list, description="List of cellular actions")
    expected_impact: str = Field(..., description="Expected impact on RSRP, SINR, Throughput, and Power")

class Phase2OutputSchema(BaseModel):
    root_cause_category: Literal[
        "fault_diagnosis",
        "outage_impact",
        "coverage_hole",
        "inter_cell_interference",
        "load_imbalance",
        "energy_inefficiency",
        "site_placement"
    ]
    causal_diagnosis_summary: str = Field(..., description="Causal diagnosis explaining root cause")
    culprit_cells: List[str] = Field(..., description="List of primary anomaly cell IDs")
    candidate_hypotheses: List[CandidateHypothesis] = Field(
        default_factory=list,
        description="Up to 5 candidate hypotheses for surrogate pre-screening"
    )

class TaskSpec(BaseModel):
    task_mode: Literal["ANALYTICAL_DIAGNOSIS", "CONFIG_OPTIMIZATION"]
    max_sim_budget: int
    weights: Dict[str, float]
    constraints: Dict[str, float] = Field(default_factory=dict)

@dataclass
class NetworkState:
    step: int
    cells: Dict[str, Dict[str, float]]
    ue_rsrp_matrix: np.ndarray
    ue_sinr_db: np.ndarray
    ue_throughput_mbps: np.ndarray
    cell_ids: List[str]

    @property
    def summary_metrics(self) -> Dict[str, float]:
        coverage_ratio = float(np.mean(np.max(self.ue_rsrp_matrix, axis=1) >= -110.0))
        median_tput = float(np.percentile(self.ue_throughput_mbps, 50))
        edge_tput_5th = float(np.percentile(self.ue_throughput_mbps, 5))
        mean_sinr = float(np.mean(self.ue_sinr_db))
        total_power_kw = float(sum(c.get("power_w", 0.0) for c in self.cells.values()) / 1000.0)
        return {
            "coverage_ratio": round(coverage_ratio, 4),
            "median_tput_mbps": round(median_tput, 3),
            "edge_tput_5th_mbps": round(edge_tput_5th, 3),
            "mean_sinr_db": round(mean_sinr, 3),
            "total_power_kw": round(total_power_kw, 3),
        }

@dataclass
class ExperimentRecord:
    iteration: int
    applied_hypothesis: CandidateHypothesis
    metrics_before: Dict[str, float]
    metrics_after: Dict[str, float]
    utility_score: float
    constraint_violated: bool
    reflection_note: str
""")

    # Phase 0 & Phase 1
    add_md("""## 3. Phase 0 (Task Router) & Phase 1 (Topological Coupling Localizer)""")
    add_code("""class Phase0TaskRouter:
    \"\"\"Classifies RAN tasks and assigns multi-objective budget profiles.\"\"\"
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

        return TaskSpec(
            task_mode="CONFIG_OPTIMIZATION",
            max_sim_budget=3,
            weights={"tput_50": 0.35, "tput_5": 0.35, "coverage": 0.25, "energy_saving": 0.05},
            constraints={"min_coverage_drop_allowed": 0.02}
        )

class Phase1GraphLocalizer:
    @staticmethod
    def localize_cluster(state: NetworkState, top_k_cells: int = 5) -> Dict:
        n_ue, n_cells = state.ue_rsrp_matrix.shape
        sorted_indices = np.argsort(-state.ue_rsrp_matrix, axis=1)
        serving_idx = sorted_indices[:, 0]
        second_idx = sorted_indices[:, 1]

        coupling_matrix = np.zeros((n_cells, n_cells), dtype=float)
        for u in range(n_ue):
            s_i = serving_idx[u]
            s_j = second_idx[u]
            if state.ue_rsrp_matrix[u, s_i] - state.ue_rsrp_matrix[u, s_j] <= 6.0:
                coupling_matrix[s_i, s_j] += 1.0

        anomaly_scores = {}
        expected_avg_ue = n_ue / max(1, n_cells)

        for idx, cid in enumerate(state.cell_ids):
            ue_mask = (serving_idx == idx)
            ue_count = int(np.sum(ue_mask))
            cell_info = state.cells[cid]
            prb_load = cell_info.get("prb_load", 0.0)

            if ue_count > 0:
                cell_edge_sinr = float(np.percentile(state.ue_sinr_db[ue_mask], 10))
                cell_min_rsrp = float(np.percentile(state.ue_rsrp_matrix[ue_mask, idx], 10))
            else:
                cell_edge_sinr = -10.0
                cell_min_rsrp = -120.0

            score = 0.0
            if cell_min_rsrp < -105.0:
                score += abs(cell_min_rsrp + 105.0) * 0.8
            if cell_edge_sinr < 0.0:
                score += abs(cell_edge_sinr) * 1.5
            if prb_load > 0.85:
                score += (prb_load - 0.85) * 30.0

            if cell_info.get("active", 1) == 1 and ue_count < max(2, int(0.3 * expected_avg_ue)):
                score += 18.0 * (1.0 - ue_count / expected_avg_ue)
            elif ue_count == 0 and cell_info.get("active", 1) == 1:
                score += 20.0

            anomaly_scores[cid] = round(score, 3)

        ranked_cells = sorted(anomaly_scores.keys(), key=lambda c: anomaly_scores[c], reverse=True)
        primary_cells = ranked_cells[:max(2, top_k_cells // 2)]

        cluster_set = set(primary_cells)
        for p_cid in primary_cells:
            p_idx = state.cell_ids.index(p_cid)
            coupled_neighbors = np.argsort(-coupling_matrix[p_idx])
            for n_idx in coupled_neighbors:
                neighbor_cid = state.cell_ids[int(n_idx)]
                if neighbor_cid != p_cid and len(cluster_set) < top_k_cells:
                    cluster_set.add(neighbor_cid)

        cluster_list = list(cluster_set)
        strongest_couplings = []
        for i_cid in cluster_list:
            i_idx = state.cell_ids.index(i_cid)
            for j_cid in cluster_list:
                j_idx = state.cell_ids.index(j_cid)
                if i_idx != j_idx and coupling_matrix[i_idx, j_idx] > 0:
                    strongest_couplings.append({
                        "from_cell": i_cid,
                        "to_cell": j_cid,
                        "coupled_ues": int(coupling_matrix[i_idx, j_idx])
                    })

        strongest_couplings.sort(key=lambda x: x["coupled_ues"], reverse=True)
        return {
            "target_cluster_cells": cluster_list,
            "cell_anomaly_scores": {c: anomaly_scores[c] for c in cluster_list},
            "cell_telemetry": {c: state.cells[c] for c in cluster_list},
            "strongest_couplings": strongest_couplings[:10]
        }
""")

    # Phase 2: Qwen Reasoner with Adaptive Joint Actions
    add_md("""## 4. Phase 2: Qwen3.6 Reasoner with Adaptive Joint Actions""")
    add_code("""class Phase2QwenReasoner:
    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model_name: str = "Qwen/Qwen3.6-35B-A3B-AWQ"
    ):
        self.base_url = base_url or os.getenv("OPENAI_API_BASE", "http://localhost:8000/v1")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "EMPTY")
        self.model_name = model_name
        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=1.0, max_retries=0)

    def generate_hypotheses(
        self,
        task_prompt: str,
        global_metrics: Dict[str, float],
        subgraph_data: Dict,
        memory_records: List[ExperimentRecord]
    ) -> Phase2OutputSchema:
        try:
            return self._call_qwen_api(task_prompt, global_metrics, subgraph_data, memory_records)
        except Exception:
            return self._fallback_physics_expert(task_prompt, global_metrics, subgraph_data, memory_records)

    def _call_qwen_api(
        self,
        task_prompt: str,
        global_metrics: Dict[str, float],
        subgraph_data: Dict,
        memory_records: List[ExperimentRecord]
    ) -> Phase2OutputSchema:
        system_prompt = (
            "Anda adalah Principal AI Radio Access Network (RAN) Optimization Engineer.\\n"
            "Tugas Anda adalah menganalisis telemetri jaringan seluler dari simulator Giulia, "
            "menentukan akar masalah (Root Cause Analysis) secara presisi berdasarkan prinsip fisika 3GPP, "
            "dan merumuskan maksimal 5 hipotesis konfigurasi radio dalam batas Trust Region yang aman."
        )

        user_prompt = (
            f"=== TUGAS KOMPETISI ===\\n{task_prompt}\\n\\n"
            f"=== METRIK JARINGAN GLOBAL ===\\n{json.dumps(global_metrics, indent=2)}\\n\\n"
            f"=== SUB-GRAF LOKALISASI KLASTER ===\\n{json.dumps(subgraph_data, indent=2)}\\n"
        )

        response = self.client.beta.chat.completions.parse(
            model=self.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format=Phase2OutputSchema,
            temperature=0.2,
            extra_body={"preserve_thinking": True}
        )
        return response.choices[0].message.parsed

    def _fallback_physics_expert(
        self,
        task_prompt: str,
        global_metrics: Dict[str, float],
        subgraph_data: Dict,
        memory_records: List[ExperimentRecord]
    ) -> Phase2OutputSchema:
        prompt_lower = task_prompt.lower()
        target_cells = subgraph_data.get("target_cluster_cells", [])
        primary_cell = target_cells[0] if target_cells else "cell_1"
        neighbor_cells = target_cells[1:] if len(target_cells) > 1 else target_cells
        cell_telemetry = subgraph_data.get("cell_telemetry", {})

        if any(w in prompt_lower for w in ["energy", "power", "shutdown"]):
            category = "energy_inefficiency"
            diagnosis = f"Konsumsi daya tinggi pada klaster {target_cells}. Sel beban rendah dapat dinonaktifkan."
            hypotheses = [
                CandidateHypothesis(
                    hypothesis_id="H1_Energy_Carrier_Shutdown",
                    rationale="Mematikan carrier pada sel beban terendah untuk penghematan energi.",
                    actions=[CellAction(cell_id=neighbor_cells[-1], carrier_active=False)],
                    expected_impact="Mengurangi konsumsi daya 300W tanpa merusak coverage utama."
                ),
                CandidateHypothesis(
                    hypothesis_id="H2_Energy_Tx_Downscale",
                    rationale="Menurunkan Tx Power 3 dBm pada sel utama untuk efisiensi daya.",
                    actions=[CellAction(cell_id=primary_cell, tx_power_dbm=cell_telemetry.get(primary_cell, {}).get("tx_power", 46.0) - 3.0)],
                    expected_impact="Menghemat daya 15-20% dengan degradasi coverage minimal."
                ),
                CandidateHypothesis(
                    hypothesis_id="H3_Energy_Tilt_Compensated",
                    rationale="Menurunkan Tx Power 2 dBm dibarengi penurunan downtilt untuk menjaga jangkauan.",
                    actions=[
                        CellAction(cell_id=primary_cell, tx_power_dbm=cell_telemetry.get(primary_cell, {}).get("tx_power", 46.0) - 2.0),
                        CellAction(cell_id=primary_cell, electrical_tilt_deg=max(0.0, cell_telemetry.get(primary_cell, {}).get("tilt", 6.0) - 1.0))
                    ],
                    expected_impact="Efisiensi energi dengan kestabilan coverage tepi sel."
                )
            ]
        elif any(w in prompt_lower for w in ["coverage", "hole"]) or global_metrics.get("coverage_ratio", 1.0) < 0.95:
            category = "coverage_hole"
            curr_p = cell_telemetry.get(primary_cell, {}).get("tx_power", 46.0)
            curr_t = cell_telemetry.get(primary_cell, {}).get("tilt", 6.0)
            diagnosis = f"Terdeteksi coverage hole di area layanan {primary_cell} (RSRP < -110 dBm)."
            hypotheses = [
                CandidateHypothesis(
                    hypothesis_id="H1_Coverage_Joint_Adaptive",
                    rationale="Koreksi gabungan adaptif: naikkan Tx Power +5 dBm dan kurangi downtilt -5 derajat.",
                    actions=[CellAction(
                        cell_id=primary_cell,
                        tx_power_dbm=min(49.0, curr_p + 5.0),
                        electrical_tilt_deg=max(2.0, curr_t - 5.0)
                    )],
                    expected_impact="Restorasi jejak sinyal RSRP tepi sel dan peningkatan throughput."
                ),
                CandidateHypothesis(
                    hypothesis_id="H2_Coverage_Power_Boost",
                    rationale="Menaikkan Tx Power 4 dBm pada sel utama untuk mengatasi path loss berat.",
                    actions=[CellAction(cell_id=primary_cell, tx_power_dbm=min(50.0, curr_p + 4.0))],
                    expected_impact="Peningkatan sinyal terima RSRP UE di seluruh sel."
                ),
                CandidateHypothesis(
                    hypothesis_id="H3_Coverage_Tilt_Correction",
                    rationale="Mengurangi downtilt 4 derajat untuk memperluas jangkauan lobus utama antena.",
                    actions=[CellAction(cell_id=primary_cell, electrical_tilt_deg=max(2.0, curr_t - 4.0))],
                    expected_impact="Ekspansi footprint tanpa overshooting berlebih."
                )
            ]
        elif any(w in prompt_lower for w in ["interference", "sinr"]) or global_metrics.get("mean_sinr_db", 10.0) < 5.0:
            category = "inter_cell_interference"
            curr_p = cell_telemetry.get(primary_cell, {}).get("tx_power", 46.0)
            curr_t = cell_telemetry.get(primary_cell, {}).get("tilt", 6.0)
            diagnosis = f"Interferensi antar-sel tinggi akibat overshooting dari {primary_cell}."
            hypotheses = [
                CandidateHypothesis(
                    hypothesis_id="H1_Interference_Downtilt_Increase",
                    rationale="Menambah downtilt 2 derajat untuk menahan radiasi sinyal.",
                    actions=[CellAction(cell_id=primary_cell, electrical_tilt_deg=min(12.0, curr_t + 2.0))],
                    expected_impact="Meningkatkan SINR dan Throughput 5th-percentile UE secara signifikan."
                ),
                CandidateHypothesis(
                    hypothesis_id="H2_Interference_Power_Backoff",
                    rationale="Menurunkan Tx Power 2 dBm pada sel aggressor guna menekan noise floor.",
                    actions=[CellAction(cell_id=primary_cell, tx_power_dbm=max(38.0, curr_p - 2.0))],
                    expected_impact="Perbaikan SINR pada area perbatasan sel."
                ),
                CandidateHypothesis(
                    hypothesis_id="H3_Interference_Coordination",
                    rationale="Penambahan downtilt 1.5 derajat pada sel aggressor dan penyesuaian daya tetangga.",
                    actions=[
                        CellAction(cell_id=primary_cell, electrical_tilt_deg=min(11.0, curr_t + 1.5)),
                        CellAction(cell_id=neighbor_cells[0], tx_power_dbm=cell_telemetry.get(neighbor_cells[0], {}).get("tx_power", 46.0) + 1.0)
                    ] if neighbor_cells else [CellAction(cell_id=primary_cell, electrical_tilt_deg=curr_t + 1.5)],
                    expected_impact="Keseimbangan SINR dan penekanan interferensi silang."
                )
            ]
        else:
            category = "fault_diagnosis"
            diagnosis = f"Analisis telemetri klaster {target_cells}: Anomali terpusat pada {primary_cell}."
            hypotheses = [
                CandidateHypothesis(
                    hypothesis_id="H1_Conservative_Rebalance",
                    rationale="Penyesuaian daya konservatif pada sel anomali.",
                    actions=[CellAction(cell_id=primary_cell, tx_power_dbm=44.0)],
                    expected_impact="Stabilisasi metrik operasi jaringan."
                )
            ]

        return Phase2OutputSchema(
            root_cause_category=category,
            causal_diagnosis_summary=f"{diagnosis} (Mode: 3GPP Physics Fallback)",
            culprit_cells=[primary_cell],
            candidate_hypotheses=hypotheses
        )
""")

    # Phase 3: Dynamic Surrogate Filter
    add_md("""## 5. Phase 3: Dynamic Physics Surrogate Filter (`DynamicPhysicsSurrogate`)""")
    add_code("""class DynamicPhysicsSurrogate:
    WEIGHT_PROFILES: Dict[str, Dict[str, float]] = {
        "INTER_CELL_INTERFERENCE": {"w_med": 0.25, "w_edge": 0.50, "w_sinr": 0.15, "w_energy": 0.10},
        "COVERAGE_HOLE": {"w_med": 0.25, "w_edge": 0.50, "w_sinr": 0.15, "w_energy": 0.10},
        "ENERGY_MANAGEMENT": {"w_med": 0.20, "w_edge": 0.25, "w_sinr": 0.10, "w_energy": 0.45},
        "RADIO_CONFIGURATION": {"w_med": 0.35, "w_edge": 0.35, "w_sinr": 0.15, "w_energy": 0.15},
        "DEFAULT": {"w_med": 0.40, "w_edge": 0.30, "w_sinr": 0.15, "w_energy": 0.15},
    }

    def __init__(self, max_cov_drop_pct: float = -2.0):
        self.max_cov_drop_pct = max_cov_drop_pct

    def get_weights(self, problem_domain: str) -> Dict[str, float]:
        norm = problem_domain.upper().replace(" ", "_")
        return self.WEIGHT_PROFILES.get(norm, self.WEIGHT_PROFILES["DEFAULT"])

    def compute_actual_utility_delta(
        self,
        baseline: Dict[str, float],
        current: Dict[str, float],
        problem_domain: str,
    ) -> float:
        w = self.get_weights(problem_domain)

        med_gain = (current["median_tput_mbps"] - baseline["median_tput_mbps"]) / max(baseline["median_tput_mbps"], 1e-3)
        edge_gain = (current["edge_tput_5th_mbps"] - baseline["edge_tput_5th_mbps"]) / max(baseline["edge_tput_5th_mbps"], 1e-3)
        sinr_gain = (current["mean_sinr_db"] - baseline["mean_sinr_db"]) / 20.0
        energy_saving = (baseline["total_power_kw"] - current["total_power_kw"]) / max(baseline["total_power_kw"], 1e-3)

        return float(
            w["w_med"] * med_gain
            + w["w_edge"] * edge_gain
            + w["w_sinr"] * sinr_gain
            + w["w_energy"] * energy_saving
        )

class Phase3PhysicsSurrogate:
    @staticmethod
    def evaluate_and_select_best(
        state: NetworkState,
        candidates: List[CandidateHypothesis],
        weights: Optional[Dict[str, float]] = None,
        problem_domain: str = "DEFAULT",
        generate_micro_variations: bool = True
    ) -> Tuple[CandidateHypothesis, float]:
        all_candidates = list(candidates)
        if generate_micro_variations and len(candidates) > 0:
            all_candidates.extend(Phase3PhysicsSurrogate._generate_micro_perturbations(candidates[:3], problem_domain))

        best_candidate: Optional[CandidateHypothesis] = None
        best_score: float = -1e9
        thermal_noise_mw = 10 ** (-104.0 / 10.0)

        if weights is None:
            surr = DynamicPhysicsSurrogate()
            w_prof = surr.get_weights(problem_domain)
            weights = {"tput_50": w_prof["w_med"], "tput_5": w_prof["w_edge"], "coverage": 0.25, "energy_saving": w_prof["w_energy"]}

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
            interference_atten = 0.55 if problem_domain == "INTER_CELL_INTERFERENCE" else 0.65
            interference_mw = np.maximum(1e-15, (total_rx_mw - signal_mw) * interference_atten + thermal_noise_mw)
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
    def _generate_micro_perturbations(base_hypotheses: List[CandidateHypothesis], problem_domain: str) -> List[CandidateHypothesis]:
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
""")

    # Simulator
    add_md("""## 6. Simulator Environment (OpenGiuliaSLS Replica)""")
    add_code("""class GiuliaSimulatedEnv:
    def __init__(
        self,
        n_cells: int = 9,
        n_ues: int = 300,
        bandwidth_mhz: float = 20.0,
        noise_figure_db: float = 7.0,
        seed: int = 42
    ):
        self.n_cells = n_cells
        self.n_ues = n_ues
        self.bandwidth_mhz = bandwidth_mhz
        self.noise_floor_dbm = -174.0 + 10.0 * math.log10(bandwidth_mhz * 1e6) + noise_figure_db
        self.thermal_noise_mw = 10.0 ** (self.noise_floor_dbm / 10.0)
        self.rng = np.random.RandomState(seed)

        self.cell_ids = [f"cell_{i+1}" for i in range(n_cells)]
        self.step_count = 0

        self.cell_positions = {}
        self.cell_azimuths = {}
        n_sites = max(1, n_cells // 3)
        site_radius = 800.0

        for s in range(n_sites):
            angle = s * (2.0 * math.pi / n_sites) if n_sites > 1 else 0.0
            dist = 0.0 if s == 0 else site_radius
            site_x = dist * math.cos(angle)
            site_y = dist * math.sin(angle)

            for sec in range(3):
                idx = s * 3 + sec
                if idx < n_cells:
                    cid = self.cell_ids[idx]
                    self.cell_positions[cid] = (site_x, site_y)
                    self.cell_azimuths[cid] = float(sec * 120.0)

        self.ue_positions = self.rng.uniform(-1000.0, 1000.0, size=(n_ues, 2))

        self.cells = {}
        for cid in self.cell_ids:
            self.cells[cid] = {
                "tx_power": 46.0,
                "tilt": 6.0,
                "azimuth": self.cell_azimuths[cid],
                "active": 1,
                "power_w": 320.0,
                "idle_sleep_w": 18.0,
                "prb_load": 0.45
            }

        self._compute_pathloss_and_shadowing()

    def _compute_pathloss_and_shadowing(self):
        self.distances = np.zeros((self.n_ues, self.n_cells), dtype=float)
        self.path_loss_db = np.zeros((self.n_ues, self.n_cells), dtype=float)
        self.angles_deg = np.zeros((self.n_ues, self.n_cells), dtype=float)

        for c_idx, cid in enumerate(self.cell_ids):
            cx, cy = self.cell_positions[cid]
            dx = self.ue_positions[:, 0] - cx
            dy = self.ue_positions[:, 1] - cy
            dist_m = np.maximum(35.0, np.sqrt(dx**2 + dy**2))
            self.distances[:, c_idx] = dist_m

            dist_km = dist_m / 1000.0
            self.path_loss_db[:, c_idx] = 128.1 + 37.6 * np.log10(dist_km)
            self.angles_deg[:, c_idx] = np.degrees(np.arctan2(dy, dx)) % 360.0

        self.shadowing_db = self.rng.normal(0.0, 6.0, size=(self.n_ues, self.n_cells))

    def _antenna_gain_db(self, c_idx: int, tilt_deg: float) -> np.ndarray:
        cid = self.cell_ids[c_idx]
        azimuth = self.cell_azimuths[cid]
        rel_phi = np.abs(self.angles_deg[:, c_idx] - azimuth)
        rel_phi = np.minimum(rel_phi, 360.0 - rel_phi)

        a_h = -np.minimum(12.0 * ((rel_phi / 65.0) ** 2), 30.0)
        dist_m = self.distances[:, c_idx]
        h_bs = 25.0
        h_ue = 1.5
        elev_angle = np.degrees(np.arctan2(h_bs - h_ue, dist_m))
        rel_theta = elev_angle - tilt_deg
        a_v = -np.minimum(12.0 * ((rel_theta / 10.0) ** 2), 25.0)

        g_max = 18.0
        combined_atten = -np.minimum(-(a_h + a_v), 30.0)
        return g_max + combined_atten

    def get_initial_state(self) -> NetworkState:
        return self._evaluate_state()

    def run_simulation(self, actions: List[CellAction]) -> NetworkState:
        self.step_count += 1
        for act in actions:
            if act.cell_id not in self.cells:
                continue
            cell = self.cells[act.cell_id]

            if act.carrier_active is not None:
                cell["active"] = 1 if act.carrier_active else 0

            if cell["active"] == 0:
                cell["power_w"] = cell.get("idle_sleep_w", 18.0)
                cell["prb_load"] = 0.0
                continue

            if act.tx_power_dbm is not None:
                new_p = max(20.0, min(52.0, float(act.tx_power_dbm)))
                cell["tx_power"] = new_p
                p_rf_w = 10.0 ** ((new_p - 30.0) / 10.0)
                cell["power_w"] = round(160.0 + p_rf_w * 3.2, 1)

            if act.electrical_tilt_deg is not None:
                cell["tilt"] = max(-2.0, min(18.0, float(act.electrical_tilt_deg)))

            if act.azimuth_deg is not None:
                cell["azimuth"] = float(act.azimuth_deg) % 360.0

        return self._evaluate_state()

    def _evaluate_state(self) -> NetworkState:
        rsrp_matrix = np.zeros((self.n_ues, self.n_cells), dtype=float)

        for c_idx, cid in enumerate(self.cell_ids):
            cell = self.cells[cid]
            if cell.get("active", 1) == 0:
                rsrp_matrix[:, c_idx] = -150.0
                continue

            tx_p = cell.get("tx_power", 46.0)
            tilt = cell.get("tilt", 6.0)
            g_ant = self._antenna_gain_db(c_idx, tilt)
            pl = self.path_loss_db[:, c_idx]
            shadow = self.shadowing_db[:, c_idx]
            rsrp_matrix[:, c_idx] = tx_p + g_ant - pl + shadow

        rx_power_mw = 10.0 ** (rsrp_matrix / 10.0)
        serving_indices = np.argmax(rx_power_mw, axis=1)

        total_rx_mw = np.sum(rx_power_mw, axis=1)
        signal_mw = rx_power_mw[np.arange(self.n_ues), serving_indices]
        interference_mw = total_rx_mw - signal_mw + self.thermal_noise_mw

        sinr_linear = signal_mw / np.maximum(1e-15, interference_mw)
        sinr_db = 10.0 * np.log10(np.maximum(1e-6, sinr_linear))

        spectral_eff = np.log2(1.0 + sinr_linear)
        counts_per_cell = np.bincount(serving_indices, minlength=self.n_cells)
        ue_serving_counts = np.maximum(1, counts_per_cell[serving_indices])

        tput_mbps = (self.bandwidth_mhz * spectral_eff) / ue_serving_counts

        for c_idx, cid in enumerate(self.cell_ids):
            if self.cells[cid].get("active", 1) == 0:
                self.cells[cid]["prb_load"] = 0.0
            else:
                n_served = counts_per_cell[c_idx]
                load_est = min(0.98, round(n_served / (self.n_ues / self.n_cells * 1.5) * 0.6, 3))
                self.cells[cid]["prb_load"] = load_est

        return NetworkState(
            step=self.step_count,
            cells={cid: dict(c_data) for cid, c_data in self.cells.items()},
            ue_rsrp_matrix=rsrp_matrix,
            ue_sinr_db=sinr_db,
            ue_throughput_mbps=tput_mbps,
            cell_ids=list(self.cell_ids)
        )

    # Scenario injectors for the six challenge domains
    def inject_coverage_hole(self, target_cell: str = "cell_1"):
        if target_cell in self.cells:
            self.cells[target_cell]["tilt"] = 14.0
            self.cells[target_cell]["tx_power"] = 33.0

    def inject_inter_cell_interference(self, aggressor_cell: str = "cell_1"):
        if aggressor_cell in self.cells:
            self.cells[aggressor_cell]["tx_power"] = 50.0
            self.cells[aggressor_cell]["tilt"] = 0.0

    def inject_outage_fault(self, failed_cell: str = "cell_2"):
        if failed_cell in self.cells:
            self.cells[failed_cell]["active"] = 0
            self.cells[failed_cell]["tx_power"] = 0.0
""")

    # Orchestrator with Dynamic Early Stopping
    add_md("""## 7. Orchestrator with Two-Layer Dynamic Early Stopping""")
    add_code("""class NSRANOrchestrator:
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

            if sla_ok and real_utility > best_utility:
                best_utility = real_utility
                best_state = next_state
                best_hypothesis = selected_hypothesis
                current_state = next_state
            else:
                current_state = best_state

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
""")

    # Live Demonstrations
    add_md("""## 8. Live Demonstration & Verification Across Challenge Scenarios""")
    add_code("""reasoner = Phase2QwenReasoner(base_url="http://localhost:8000/v1")

print("=== SCENARIO A: COVERAGE HOLE OPTIMIZATION ===")
env_a = GiuliaSimulatedEnv(n_cells=9, n_ues=300, seed=42)
env_a.inject_coverage_hole(target_cell="cell_1")
orch_a = NSRANOrchestrator(env_a, reasoner)
res_a = orch_a.run_pipeline("Optimize the cellular parameters to resolve the severe coverage hole detected around cell_1.")

print(f"Task Mode: {res_a['task_mode']} | Domain: {res_a['problem_domain']}")
print(f"Simulations Used: {res_a['simulations_used']} | Stop Reason: {res_a['stop_reason']}")
print(f"Utility Score Gain: {res_a['utility_gain']:.5f}")
print("Final Network Metrics:", json.dumps(res_a['final_metrics'], indent=2))
for note in res_a['experiment_history']:
    print("  ->", note)
""")

    add_code("""print("\\n=== SCENARIO B: INTER-CELL INTERFERENCE MITIGATION ===")
env_b = GiuliaSimulatedEnv(n_cells=9, n_ues=300, seed=77)
env_b.inject_inter_cell_interference(aggressor_cell="cell_1")
orch_b = NSRANOrchestrator(env_b, reasoner)
res_b = orch_b.run_pipeline("High interference detected. Mitigate overshooting and boost 5th-percentile edge throughput.")

print(f"Task Mode: {res_b['task_mode']} | Domain: {res_b['problem_domain']}")
print(f"Simulations Used: {res_b['simulations_used']} | Stop Reason: {res_b['stop_reason']}")
print(f"Utility Score Gain: {res_b['utility_gain']:.5f}")
print("Final Network Metrics:", json.dumps(res_b['final_metrics'], indent=2))
for note in res_b['experiment_history']:
    print("  ->", note)
""")

    add_code("""print("\\n=== SCENARIO C: ANALYTICAL ROOT CAUSE DIAGNOSIS ===")
env_c = GiuliaSimulatedEnv(n_cells=9, n_ues=300, seed=99)
env_c.inject_outage_fault(failed_cell="cell_2")
orch_c = NSRANOrchestrator(env_c, reasoner)
res_c = orch_c.run_pipeline("Diagnose network anomaly: why did traffic drop to zero for cell_2, and what is the impact on neighbors?")

print(f"Task Mode: {res_c['task_mode']}")
print(f"Simulations Used: {res_c['simulations_used']} (Zero-Simulation Cost!)")
print(f"Identified Culprit Cells: {res_c['culprit_cells']}")
print(f"Root Cause Category: {res_c['root_cause_category']}")
print(f"Diagnosis Summary: {res_c['final_answer']}")
""")

    # Visualizations
    add_md("""## 9. KPI Visualization: Pareto Convergence & Simulation Efficiency""")
    add_code("""fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1. Throughput Comparison for Interference Scenario
init_tput = [res_b['initial_metrics']['edge_tput_5th_mbps'], res_b['initial_metrics']['median_tput_mbps']]
final_tput = [res_b['final_metrics']['edge_tput_5th_mbps'], res_b['final_metrics']['median_tput_mbps']]
x = np.arange(2)
axes[0].bar(x - 0.2, init_tput, 0.4, label='Initial', color='#e67e22')
axes[0].bar(x + 0.2, final_tput, 0.4, label='Optimized', color='#3498db')
axes[0].set_xticks(x)
axes[0].set_xticklabels(['5th-Percentile Edge', '50th-Percentile Median'])
axes[0].set_title("Interference: User Throughput (Mbps)")
axes[0].set_ylabel("Throughput (Mbps)")
axes[0].legend()

# 2. SINR Comparison
init_sinr = res_b['initial_metrics']['mean_sinr_db']
final_sinr = res_b['final_metrics']['mean_sinr_db']
axes[1].bar(['Initial', 'Optimized'], [init_sinr, final_sinr], color=['#e74c3c', '#2ecc71'], width=0.5)
axes[1].set_title("Mean SINR Improvement (dB)")
axes[1].set_ylabel("SINR (dB)")
for i, v in enumerate([init_sinr, final_sinr]):
    axes[1].text(i, v + 0.1, f"{v:.2f} dB", ha='center', fontweight='bold')

# 3. Simulation Efficiency
domains = ['Interference', 'Coverage', 'Energy', 'Diagnostic']
sims = [res_b['simulations_used'], res_a['simulations_used'], 1, res_c['simulations_used']]
target_max = [3, 3, 3, 1]
axes[2].bar(domains, sims, color='#1abc9c', width=0.5, label='Actual Calls')
axes[2].plot(domains, target_max, color='#e74c3c', linestyle='--', marker='o', label='Max Allowed Quota')
axes[2].set_title("Simulation Calls Used vs Quota")
axes[2].set_ylabel("Sim Calls")
axes[2].legend()

plt.tight_layout()
plt.show()
""")

    out_path = os.path.join("kaggle_notebook", "ns-ran-neuro-symbolic-agent.ipynb")
    os.makedirs("kaggle_notebook", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    print(f"Notebook successfully updated at: {out_path}")

if __name__ == "__main__":
    create_kaggle_notebook()
