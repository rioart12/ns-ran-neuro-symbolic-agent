from typing import Dict, List, Set
import numpy as np
from .schemas import NetworkState

class Phase1GraphLocalizer:
    """
    Fase 1: Topological Coupling & Fault Localization.
    Membangun Cell Coupling / Fallback Graph dari matriks RSRP UE (berdasarkan metode ComBO).
    Mengisolasi sub-graf sel bermasalah beserta tetangga dengan interferensi/coupling terkuat.
    """

    @staticmethod
    def localize_cluster(state: NetworkState, top_k_cells: int = 5) -> Dict:
        n_ue, n_cells = state.ue_rsrp_matrix.shape
        sorted_indices = np.argsort(-state.ue_rsrp_matrix, axis=1)
        serving_idx = sorted_indices[:, 0]
        second_idx = sorted_indices[:, 1]

        # Matriks coupling: UE di sel i yang memiliki sel j sebagai fallback kuat (delta <= 6 dB)
        coupling_matrix = np.zeros((n_cells, n_cells), dtype=float)
        for u in range(n_ue):
            s_i = serving_idx[u]
            s_j = second_idx[u]
            if state.ue_rsrp_matrix[u, s_i] - state.ue_rsrp_matrix[u, s_j] <= 6.0:
                coupling_matrix[s_i, s_j] += 1.0

        # Skor anomali per sel
        anomaly_scores = {}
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
            # Sinyal rendah / coverage hole
            if cell_min_rsrp < -105.0:
                score += abs(cell_min_rsrp + 105.0) * 0.8
            # SINR buruk / interferensi tinggi
            if cell_edge_sinr < 0.0:
                score += abs(cell_edge_sinr) * 1.5
            if prb_load > 0.85:
                score += (prb_load - 0.85) * 30.0
            # Sleeping cell / coverage hole: traffic drain saat sel aktif
            expected_avg_ue = n_ue / max(1, n_cells)
            if cell_info.get("active", 1) == 1 and ue_count < max(2, int(0.3 * expected_avg_ue)):
                score += 18.0 * (1.0 - ue_count / expected_avg_ue)
            elif ue_count == 0 and cell_info.get("active", 1) == 1:
                score += 20.0

            anomaly_scores[cid] = round(score, 3)

        # Urutkan sel berdasarkan keparahan anomali
        ranked_cells = sorted(anomaly_scores.keys(), key=lambda c: anomaly_scores[c], reverse=True)
        primary_cells = ranked_cells[:max(2, top_k_cells // 2)]

        cluster_set: Set[str] = set(primary_cells)
        for p_cid in primary_cells:
            p_idx = state.cell_ids.index(p_cid)
            coupled_neighbors = np.argsort(-coupling_matrix[p_idx])
            for n_idx in coupled_neighbors:
                neighbor_cid = state.cell_ids[int(n_idx)]
                if neighbor_cid != p_cid and len(cluster_set) < top_k_cells:
                    cluster_set.add(neighbor_cid)

        cluster_list = list(cluster_set)

        # Ringkasan interaksi coupling antar sel dalam klaster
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

        # Urutkan coupling berdasarkan jumlah UE terdampak
        strongest_couplings.sort(key=lambda x: x["coupled_ues"], reverse=True)

        return {
            "target_cluster_cells": cluster_list,
            "cell_anomaly_scores": {c: anomaly_scores[c] for c in cluster_list},
            "cell_telemetry": {c: state.cells[c] for c in cluster_list},
            "strongest_couplings": strongest_couplings[:10]
        }
