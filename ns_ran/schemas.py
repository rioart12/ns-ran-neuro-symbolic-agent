from typing import Dict, List, Optional, Literal
from dataclasses import dataclass, field
import numpy as np
from pydantic import BaseModel, Field

class CellAction(BaseModel):
    cell_id: str = Field(..., description="ID sel target yang dimodifikasi")
    tx_power_dbm: Optional[float] = Field(None, description="Daya pancar baru dalam dBm (rentang 30.0 - 52.0)")
    electrical_tilt_deg: Optional[float] = Field(None, description="Sudut tilt antena dalam derajat (rentang -2.0 - 15.0)")
    azimuth_deg: Optional[float] = Field(None, description="Sudut azimuth antena dalam derajat (0 - 359)")
    carrier_active: Optional[bool] = Field(None, description="Status aktif sel (False untuk carrier shutdown/sleep)")

class CandidateHypothesis(BaseModel):
    hypothesis_id: str = Field(..., description="Pengenal unik hipotesis (misal: H1, H2)")
    rationale: str = Field(..., description="Alasan fisika radio mengapa konfigurasi ini diusulkan")
    actions: List[CellAction] = Field(default_factory=list, description="Daftar aksi penyesuaian sel")
    expected_impact: str = Field(..., description="Ekspektasi dampak terhadap KPI (RSRP, SINR, Throughput, Power)")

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
    causal_diagnosis_summary: str = Field(..., description="Penjelasan teknis akar masalah berdasarkan RSRP/SINR/Load")
    culprit_cells: List[str] = Field(..., description="Daftar ID sel yang menjadi sumber masalah")
    candidate_hypotheses: List[CandidateHypothesis] = Field(
        default_factory=list,
        description="Maksimal 5 hipotesis konfigurasi berbeda untuk diuji di Surrogate Model"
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
