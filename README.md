# 📡 NS-RAN: Neuro-Symbolic AI Agent for Radio Access Networks
### ITU & GSMA AI Agents for RAN Challenge (OpenGiuliaSLS & Qwen3.6-35B-A3B)

Repository ini mengimplementasikan **6-Phase Neuro-Symbolic RAN Agent** untuk kompetisi ITU & GSMA AI Agents for RAN Challenge. Agen menggabungkan penalaran berbasis Large Language Model (`Qwen/Qwen3.6-35B-A3B`) dengan perhitungan matematis fisika radio 3GPP dan topologi graf untuk mengoptimalkan performa jaringan seluler heterogen pada simulator **OpenGiuliaSLS**.

---

## 🚀 Arsitektur 6 Fase

```
[Input Task & Initial Giulia Telemetry]
                 │
                 ▼
┌──────────────────────────────────────────────────────────┐
│ FASE 0: Task Router & Budget Allocator                   │
│ - Klasifikasi: ANALYTICAL (B_max=1) vs CONFIG (B_max=3)  │
│ - Ekstraksi Target SLA & Batasan (Constraints)           │
└────────────────────────┬─────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────┐
│ FASE 1: Topological Coupling & Fault Localization        │
│ - Bangun Matriks Coupling / Fallback Graph dari RSRP     │
│ - Isolasi Klaster Sel Bermasalah C_k (2-6 BTS)           │
└────────────────────────┬─────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────┐
│ FASE 2: Causal Diagnosis & Hypothesis (Qwen3.6-35B-A3B)  │◄─────────┐
│ - Input: Sub-graf C_k + Aturan Fisika RAN + Memory Bank  │          │
│ - Output: Root Cause + K=5 Kandidat Konfigurasi          │          │
└───────────┬──────────────────────────────────┬───────────┘          │
            │ (Jika ANALYTICAL)                │ (Jika CONFIG)        │
            │                                  ▼                      │
            │    ┌─────────────────────────────────────────────────┐  │
            │    │ FASE 3: Physics-Informed Surrogate Screening    │  │
            │    │ - Uji 25 variasi mikro via Link-Budget & LGBM   │  │
            │    │ - Filter Guardrail -> Pilih 1 Kandidat Terbaik  │  │
            │    └─────────────────────────────┬───────────────────┘  │
            │                                  │                      │
            │                                  ▼                      │
            │    ┌─────────────────────────────────────────────────┐  │
            │    │ FASE 4: Controlled Giulia Execution             │  │
            │    │ - Panggil Simulator Giulia (1 Kuota Simulasi)   │  │
            │    │ - Ambil Metrik Baru (RSRP, SINR, Tput, Power)   │  │
            │    └─────────────────────────────┬───────────────────┘  │
            │                                  │                      │
            ▼                                  ▼                      │
┌──────────────────────────────────────────────────────────┐          │
│ FASE 5: Pareto Verification & Sensitivity Memory         │          │
│ - Hitung Delta Metrik & Gradien Sensitivitas Parameter   │──────────┘
│ - Cek SLA Terpenuhi ATAU Kuota Habis (t == B_max)        │ (Loop jika belum
└────────────────────────┬─────────────────────────────────┘  optimal & t < B_max)
                         │ (Selesai)
                         ▼
         [Output Konfigurasi / Analisis Terbaik]
```

---

## 📂 Struktur Repositori

```
challage/
├── ns_ran/
│   ├── __init__.py            # Export modul utama
│   ├── schemas.py             # Data class & skema Pydantic (CellAction, CandidateHypothesis, dll)
│   ├── task_router.py         # Fase 0: Task Router & Budget Allocator
│   ├── graph_localizer.py     # Fase 1: Graph Coupling & Anomaly Isolator (ComBO)
│   ├── qwen_reasoner.py       # Fase 2: Qwen3.6 Reasoner + Fallback 3GPP Physics Engine
│   ├── physics_surrogate.py   # Fase 3: Zero-Cost Physics Surrogate Pre-Screening
│   ├── simulator.py           # Lingkungan replika 3GPP OpenGiuliaSLS & scenario injector
│   └── orchestrator.py        # Fase 4 & 5: Pareto Elitism, Rollback & Early Stopping
├── tests/
│   └── test_pipeline.py       # Unit test komprehensif ke-6 fase pipeline
├── kaggle_notebook/
│   ├── ns-ran-neuro-symbolic-agent.ipynb  # Notebook lengkap siap eksekusi di Kaggle
│   └── kernel-metadata.json   # Konfigurasi Kaggle Kernel (GPU, Internet on)
├── anti-slop/
│   └── audit-001-2026-11-17.md# Audit hygiene komentar kode (Mode 2)
├── build_kaggle_notebook.py   # Script generator notebook Kaggle
└── README.md
```

---

## ⚡ Eksekusi Lokal & Unit Testing

Jalankan pengujian unit lokal untuk memvalidasi seluruh fase:

```bash
python -m unittest discover -s tests
```

Output:
```
.....
----------------------------------------------------------------------
Ran 5 tests in 12.755s

OK
```

---

## 🌐 Eksekusi di Kaggle (Dual T4 GPU)

Notebook telah berhasil dibuat, dipush, dan dieksekusi secara otomatis di platform Kaggle:

* **URL Kernel Kaggle:** [https://www.kaggle.com/code/muhammadrior/ns-ran-neuro-symbolic-agent-for-ran-optimization](https://www.kaggle.com/code/muhammadrior/ns-ran-neuro-symbolic-agent-for-ran-optimization)
* **Status:** `COMPLETE` (Diverifikasi via Kaggle API)
* **Hasil Pengujian di Kaggle:**
  - **Skenario A (Coverage Hole):** Agen berhasil mendeteksi sel anomali, mengoptimalkan daya dan tilt, mencapai rasio coverage $100\%$ dalam kuota $3$ iterasi.
  - **Skenario B (Inter-Cell Interference):** Agen menurunkan overshooting dan memulihkan edge throughput $5\text{th-percentile}$ dengan penghematan daya RF.
  - **Skenario C (Fault Diagnosis):** Mengidentifikasi akar masalah outage pada sel yang mati dengan biaya **$0$ panggilan simulasi**.
