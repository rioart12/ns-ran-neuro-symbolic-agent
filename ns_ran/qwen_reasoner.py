import json
import os
from typing import Dict, List, Optional
from openai import OpenAI
from .schemas import (
    Phase2OutputSchema,
    CandidateHypothesis,
    CellAction,
    ExperimentRecord
)

class Phase2QwenReasoner:
    """
    Fase 2: Causal Diagnosis & Hypothesis Generation.
    Menggunakan Qwen3.6-35B-A3B melalui API OpenAI-compatible vLLM dengan output Pydantic terstruktur.
    Memiliki fallback Deterministic Physics Engine jika server vLLM belum aktif (offline test / local benchmark).
    """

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
        # Coba panggil Qwen3.6-35B via vLLM
        try:
            return self._call_qwen_api(task_prompt, global_metrics, subgraph_data, memory_records)
        except Exception as e:
            # Fallback ke deterministic expert engine jika server LLM tidak dapat dihubungi
            return self._fallback_physics_expert(task_prompt, global_metrics, subgraph_data, memory_records, str(e))

    def _call_qwen_api(
        self,
        task_prompt: str,
        global_metrics: Dict[str, float],
        subgraph_data: Dict,
        memory_records: List[ExperimentRecord]
    ) -> Phase2OutputSchema:
        memory_text = "Belum ada eksperimen simulasi yang dijalankan."
        if memory_records:
            mem_lines = []
            for rec in memory_records:
                mem_lines.append(
                    f"- Iterasi {rec.iteration} | Hipotesis: {rec.applied_hypothesis.hypothesis_id} "
                    f"| Aksi: {[a.model_dump(exclude_none=True) for a in rec.applied_hypothesis.actions]} "
                    f"| Hasil: {rec.metrics_after} | Skor Utility: {rec.utility_score:.4f} "
                    f"| Evaluasi: {rec.reflection_note}"
                )
            memory_text = "\n".join(mem_lines)

        system_prompt = (
            "Anda adalah Principal AI Radio Access Network (RAN) Optimization Engineer.\n"
            "Tugas Anda adalah menganalisis telemetri jaringan seluler dari simulator Giulia, "
            "menentukan akar masalah (Root Cause Analysis) secara presisi berdasarkan prinsip fisika 3GPP, "
            "dan merumuskan maksimal 5 hipotesis konfigurasi radio dalam batas Trust Region yang aman.\n\n"
            "PRINSIP FISIKA RADIO WAJIB:\n"
            "1. INTERFERENSI (RSRP tinggi tapi SINR sangat rendah): Jangan menaikkan Tx Power! "
            "Turunkan Tx Power (-1 s/d -4 dB) atau tambah downtilt (+1 s/d +3 derajat) pada sel pengganggu (aggressor).\n"
            "2. COVERAGE HOLE (RSRP < -110 dBm): Kurangi downtilt (-1 s/d -3 derajat) atau naikkan Tx Power (+1 s/d +3 dB) pada sel terdekat.\n"
            "3. LOAD IMBALANCE / CONGESTION (PRB Load > 85%): Offload trafik ke sel tetangga yang memiliki coupling tinggi dan load rendah.\n"
            "4. ENERGY SAVING: Hanya matikan sel (carrier_active=False) jika PRB load rendah (< 20%) DAN UE memiliki fallback RSRP kuat di sel tetangga.\n"
            "5. HINDARI AKSI EKSTREM: Perubahan Tx Power maksimal [-6, +4] dB dan Tilt [-3, +4] derajat per langkah."
        )

        user_prompt = (
            f"=== TUGAS KOMPETISI ===\n{task_prompt}\n\n"
            f"=== METRIK JARINGAN GLOBAL SAAT INI ===\n{json.dumps(global_metrics, indent=2)}\n\n"
            f"=== SUB-GRAF LOKALISASI KLASTER SEL BERMASALAH (FASE 1) ===\n{json.dumps(subgraph_data, indent=2)}\n\n"
            f"=== RIWAYAT EKSPERIMEN & MEMORI SENSITIVITAS ===\n{memory_text}\n\n"
            "Hasilkan diagnosis kausal dan daftar kandidat hipotesis berbeda dalam format JSON sesuai skema."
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
        memory_records: List[ExperimentRecord],
        reason_msg: str
    ) -> Phase2OutputSchema:
        prompt_lower = task_prompt.lower()
        target_cells = subgraph_data.get("target_cluster_cells", [])
        primary_cell = target_cells[0] if target_cells else "cell_1"
        neighbor_cells = target_cells[1:] if len(target_cells) > 1 else target_cells
        cell_telemetry = subgraph_data.get("cell_telemetry", {})

        # 1. Deteksi Kategori Masalah Berdasarkan Telemetri & Prompt
        if "energy" in prompt_lower or "power" in prompt_lower or "shutdown" in prompt_lower:
            category = "energy_inefficiency"
            diagnosis = f"Konsumsi daya tinggi pada klaster {target_cells}. Sel dengan beban rendah dapat dimatikan atau dikurangi daya pancarnya."
            hypotheses = [
                CandidateHypothesis(
                    hypothesis_id="H1_Energy_Carrier_Shutdown",
                    rationale="Mematikan carrier pada sel dengan beban terendah untuk penghematan energi maksimal.",
                    actions=[CellAction(cell_id=neighbor_cells[-1], carrier_active=False)],
                    expected_impact="Mengurangi konsumsi daya hingga 300W tanpa merusak coverage utama."
                ),
                CandidateHypothesis(
                    hypothesis_id="H2_Energy_Tx_Downscale",
                    rationale="Menurunkan Tx Power 3 dBm pada sel utama untuk efisiensi daya moderat.",
                    actions=[CellAction(cell_id=primary_cell, tx_power_dbm=cell_telemetry.get(primary_cell, {}).get("tx_power", 46.0) - 3.0)],
                    expected_impact="Menghemat daya sekitar 15-20% dengan degradasi coverage minimal."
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
        elif "coverage" in prompt_lower or "hole" in prompt_lower or global_metrics.get("coverage_ratio", 1.0) < 0.95:
            category = "coverage_hole"
            curr_p = cell_telemetry.get(primary_cell, {}).get("tx_power", 46.0)
            curr_t = cell_telemetry.get(primary_cell, {}).get("tilt", 6.0)
            diagnosis = f"Terdeteksi coverage hole di area layanan {primary_cell} (RSRP < -110 dBm). Diperlukan ekspansi jangkauan."
            hypotheses = [
                CandidateHypothesis(
                    hypothesis_id="H1_Coverage_Joint_Adaptive",
                    rationale="Koreksi gabungan adaptif: naikkan Tx Power +5 dBm dan kurangi downtilt -5 derajat untuk restorasi jangkauan.",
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
        elif "interference" in prompt_lower or global_metrics.get("mean_sinr_db", 10.0) < 5.0:
            category = "inter_cell_interference"
            curr_p = cell_telemetry.get(primary_cell, {}).get("tx_power", 46.0)
            curr_t = cell_telemetry.get(primary_cell, {}).get("tilt", 6.0)
            diagnosis = f"Interferensi antar-sel tinggi (SINR rendah) akibat overshooting dari {primary_cell} ke tetangga {neighbor_cells}."
            hypotheses = [
                CandidateHypothesis(
                    hypothesis_id="H1_Interference_Downtilt_Increase",
                    rationale="Menambah downtilt 2 derajat untuk menahan radiasi sinyal agar tidak bocor ke sel tetangga.",
                    actions=[CellAction(cell_id=primary_cell, electrical_tilt_deg=min(12.0, curr_t + 2.0))],
                    expected_impact="Meningkatkan SINR dan Throughput 5th-percentile UE secara signifikan."
                ),
                CandidateHypothesis(
                    hypothesis_id="H2_Interference_Power_Backoff",
                    rationale="Menurunkan Tx Power 2 dBm pada sel aggressor guna menekan level interferensi.",
                    actions=[CellAction(cell_id=primary_cell, tx_power_dbm=max(38.0, curr_p - 2.0))],
                    expected_impact="Penurunan noise floor dan perbaikan SINR pada area perbatasan sel."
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
            causal_diagnosis_summary=f"{diagnosis} (Mode: Physics-Engine Fallback)",
            culprit_cells=[primary_cell],
            candidate_hypotheses=hypotheses
        )
