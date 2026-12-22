import math
from typing import Dict, List, Optional, Tuple
import numpy as np
from .schemas import NetworkState, CellAction

class GiuliaSimulatedEnv:
    """
    Simulasi Radio Access Network (RAN) berstandar 3GPP sebagai replika lingkungan OpenGiuliaSLS.
    Memodelkan propagasi radio riil: Pathloss Urban Macro (3GPP 38.901), pola radiasi 3D antena sektor,
    interferensi multi-sel, penjadwalan PRB, kapasitas Shannon, dan konsumsi daya dinamis.
    """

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

        # Inisialisasi posisi sel (tata letak heksagonal 3-site dengan masing-masing 3 sektor)
        self.cell_positions = {}
        self.cell_azimuths = {}
        n_sites = max(1, n_cells // 3)
        site_radius = 800.0  # meter antar site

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

        # Inisialisasi posisi UE secara acak dalam area cakupan 2 km x 2 km
        self.ue_positions = self.rng.uniform(-1000.0, 1000.0, size=(n_ues, 2))

        # Atribut konfigurasi sel dasar
        self.cells = {}
        for cid in self.cell_ids:
            self.cells[cid] = {
                "tx_power": 46.0,          # dBm (40 Watt RF)
                "tilt": 6.0,               # derajat electrical downtilt
                "azimuth": self.cell_azimuths[cid],
                "active": 1,
                "power_w": 320.0,          # 40W RF * 2.5 (PA efficiency) + 220W baseband/cooling
                "idle_sleep_w": 18.0,
                "prb_load": 0.45
            }

        self._compute_pathloss_and_shadowing()

    def _compute_pathloss_and_shadowing(self):
        """Menghitung jarak dan path loss 3GPP Urban Macro untuk seluruh pasangan UE - Sel."""
        self.distances = np.zeros((self.n_ues, self.n_cells), dtype=float)
        self.path_loss_db = np.zeros((self.n_ues, self.n_cells), dtype=float)
        self.angles_deg = np.zeros((self.n_ues, self.n_cells), dtype=float)

        for c_idx, cid in enumerate(self.cell_ids):
            cx, cy = self.cell_positions[cid]
            dx = self.ue_positions[:, 0] - cx
            dy = self.ue_positions[:, 1] - cy
            dist_m = np.maximum(35.0, np.sqrt(dx**2 + dy**2))
            self.distances[:, c_idx] = dist_m

            # 3GPP 38.901 Urban Macro Path Loss Model pada 2.1 GHz: PL = 128.1 + 37.6 * log10(d_km)
            dist_km = dist_m / 1000.0
            self.path_loss_db[:, c_idx] = 128.1 + 37.6 * np.log10(dist_km)

            # Sudut relatif terhadap sumbu X
            rel_angle = np.degrees(np.arctan2(dy, dx)) % 360.0
            self.angles_deg[:, c_idx] = rel_angle

        # Shadow fading log-normal dengan deviasi standar 6 dB
        self.shadowing_db = self.rng.normal(0.0, 6.0, size=(self.n_ues, self.n_cells))

    def _antenna_gain_db(self, c_idx: int, tilt_deg: float) -> np.ndarray:
        """Pola radiasi antena 3D 3GPP (kombinasi horizontal sektor 65 deg dan vertical tilt)."""
        cid = self.cell_ids[c_idx]
        azimuth = self.cell_azimuths[cid]
        rel_phi = np.abs(self.angles_deg[:, c_idx] - azimuth)
        rel_phi = np.minimum(rel_phi, 360.0 - rel_phi)

        # Pola Horizontal 3-sektor (3GPP TR 38.901)
        a_h = -np.minimum(12.0 * ((rel_phi / 65.0) ** 2), 30.0)

        # Pola Vertikal (downtilt attenuation)
        dist_m = self.distances[:, c_idx]
        h_bs = 25.0  # tinggi antena BS
        h_ue = 1.5   # tinggi UE
        elev_angle = np.degrees(np.arctan2(h_bs - h_ue, dist_m))
        rel_theta = elev_angle - tilt_deg
        a_v = -np.minimum(12.0 * ((rel_theta / 10.0) ** 2), 25.0)

        g_max = 18.0  # dBi
        combined_atten = -np.minimum(-(a_h + a_v), 30.0)
        return g_max + combined_atten

    def get_initial_state(self) -> NetworkState:
        """Menghasilkan state observasi awal tanpa mengubah parameter."""
        return self._evaluate_state()

    def run_simulation(self, actions: List[CellAction]) -> NetworkState:
        """
        Mengeksekusi aksi modifikasi sel ke simulator (memotong kuota simulasi)
        dan mengembalikan state observasi terkini.
        """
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
                new_p = max(30.0, min(52.0, float(act.tx_power_dbm)))
                cell["tx_power"] = new_p
                # Konsumsi daya RF + Baseband
                p_rf_w = 10.0 ** ((new_p - 30.0) / 10.0)
                cell["power_w"] = round(160.0 + p_rf_w * 3.2, 1)

            if act.electrical_tilt_deg is not None:
                cell["tilt"] = max(-2.0, min(15.0, float(act.electrical_tilt_deg)))

            if act.azimuth_deg is not None:
                cell["azimuth"] = float(act.azimuth_deg) % 360.0

        return self._evaluate_state()

    def _evaluate_state(self) -> NetworkState:
        """Menghitung matriks RSRP, SINR, Throughput, dan PRB load saat ini."""
        rsrp_matrix = np.zeros((self.n_ues, self.n_cells), dtype=float)

        for c_idx, cid in enumerate(self.cell_ids):
            cell = self.cells[cid]
            if cell.get("active", 1) == 0:
                rsrp_matrix[:, c_idx] = -150.0  # Sel nonaktif
                continue

            tx_p = cell.get("tx_power", 46.0)
            tilt = cell.get("tilt", 6.0)
            g_ant = self._antenna_gain_db(c_idx, tilt)
            pl = self.path_loss_db[:, c_idx]
            shadow = self.shadowing_db[:, c_idx]

            # RSRP = Tx_Power + Gain - PathLoss + Shadowing
            rsrp_matrix[:, c_idx] = tx_p + g_ant - pl + shadow

        # Konversi ke miliWatt untuk perhitungan SINR
        rx_power_mw = 10.0 ** (rsrp_matrix / 10.0)
        serving_indices = np.argmax(rx_power_mw, axis=1)

        total_rx_mw = np.sum(rx_power_mw, axis=1)
        signal_mw = rx_power_mw[np.arange(self.n_ues), serving_indices]
        interference_mw = total_rx_mw - signal_mw + self.thermal_noise_mw

        sinr_linear = signal_mw / np.maximum(1e-15, interference_mw)
        sinr_db = 10.0 * np.log10(np.maximum(1e-6, sinr_linear))

        # Perhitungan Throughput berdasarkan Shannon Spectral Efficiency & PRB Sharing
        spectral_eff = np.log2(1.0 + sinr_linear)
        counts_per_cell = np.bincount(serving_indices, minlength=self.n_cells)
        ue_serving_counts = np.maximum(1, counts_per_cell[serving_indices])

        tput_mbps = (self.bandwidth_mhz * spectral_eff) / ue_serving_counts

        # Update PRB load per sel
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
        """Menginjeksikan degradasi coverage hole (downtilt berlebih & penurunan daya)."""
        if target_cell in self.cells:
            self.cells[target_cell]["tilt"] = 14.0
            self.cells[target_cell]["tx_power"] = 33.0

    def inject_inter_cell_interference(self, aggressor_cell: str = "cell_1"):
        """Menginjeksikan overshooting interferensi (daya maksimal, tilt 0 derajat)."""
        if aggressor_cell in self.cells:
            self.cells[aggressor_cell]["tx_power"] = 50.0
            self.cells[aggressor_cell]["tilt"] = 0.0

    def inject_outage_fault(self, failed_cell: str = "cell_2"):
        """Menginjeksikan kegagalan BTS (sleeping cell / shutdown)."""
        if failed_cell in self.cells:
            self.cells[failed_cell]["active"] = 0
            self.cells[failed_cell]["tx_power"] = 0.0
