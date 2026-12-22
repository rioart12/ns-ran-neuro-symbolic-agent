import unittest
import numpy as np
from ns_ran import (
    CellAction,
    CandidateHypothesis,
    Phase2OutputSchema,
    NetworkState,
    Phase0TaskRouter,
    Phase1GraphLocalizer,
    Phase3PhysicsSurrogate,
    Phase2QwenReasoner,
    GiuliaSimulatedEnv,
    NSRANOrchestrator
)

class TestNSRANPipeline(unittest.TestCase):
    def setUp(self):
        self.env = GiuliaSimulatedEnv(n_cells=9, n_ues=150, seed=123)
        self.reasoner = Phase2QwenReasoner(base_url="http://localhost:8000/v1")
        self.orchestrator = NSRANOrchestrator(self.env, self.reasoner)

    def test_phase0_task_router(self):
        prompt_diag = "Analyze the network logs and identify the cause of the sudden drop in RSRP for cell_1"
        spec_diag = Phase0TaskRouter.analyze_task(prompt_diag)
        self.assertEqual(spec_diag.task_mode, "ANALYTICAL_DIAGNOSIS")
        self.assertEqual(spec_diag.max_sim_budget, 1)

        prompt_opt = "Optimize the antenna tilts and transmit powers to resolve the coverage hole in the cluster"
        spec_opt = Phase0TaskRouter.analyze_task(prompt_opt)
        self.assertEqual(spec_opt.task_mode, "CONFIG_OPTIMIZATION")
        self.assertEqual(spec_opt.max_sim_budget, 3)
        self.assertGreater(spec_opt.weights["coverage"], 0.3)

        prompt_energy = "Maximize energy saving by shutting down underutilized carriers without violating coverage SLA"
        spec_energy = Phase0TaskRouter.analyze_task(prompt_energy)
        self.assertGreater(spec_energy.weights["energy_saving"], 0.2)

    def test_phase1_graph_localizer(self):
        self.env.inject_coverage_hole(target_cell="cell_1")
        state = self.env.get_initial_state()
        cluster_info = Phase1GraphLocalizer.localize_cluster(state, top_k_cells=4)

        self.assertIn("target_cluster_cells", cluster_info)
        self.assertIn("cell_anomaly_scores", cluster_info)
        self.assertIn("cell_1", cluster_info["target_cluster_cells"])
        self.assertGreaterEqual(cluster_info["cell_anomaly_scores"]["cell_1"], 0.0)

    def test_phase3_physics_surrogate(self):
        state = self.env.get_initial_state()
        candidates = [
            CandidateHypothesis(
                hypothesis_id="H1_Safe_Power_Up",
                rationale="Boost power slightly",
                actions=[CellAction(cell_id="cell_1", tx_power_dbm=48.0)],
                expected_impact="Higher RSRP"
            ),
            CandidateHypothesis(
                hypothesis_id="H2_Dangerous_Shutdown",
                rationale="Shut down all active carriers",
                actions=[
                    CellAction(cell_id="cell_1", carrier_active=False),
                    CellAction(cell_id="cell_2", carrier_active=False),
                    CellAction(cell_id="cell_3", carrier_active=False)
                ],
                expected_impact="Zero power, zero coverage"
            )
        ]
        weights = {"tput_50": 0.35, "tput_5": 0.35, "coverage": 0.25, "energy_saving": 0.05}
        best_cand, best_score = Phase3PhysicsSurrogate.evaluate_and_select_best(
            state, candidates, weights, generate_micro_variations=False
        )

        self.assertIsNotNone(best_cand)
        self.assertEqual(best_cand.hypothesis_id, "H1_Safe_Power_Up")

    def test_end_to_end_coverage_optimization(self):
        self.env.inject_coverage_hole(target_cell="cell_1")
        prompt = "Optimize radio configuration to fix coverage hole around cell_1 while preserving throughput"
        result = self.orchestrator.run_pipeline(prompt)

        self.assertEqual(result["task_mode"], "CONFIG_OPTIMIZATION")
        self.assertLessEqual(result["simulations_used"], 3)
        self.assertIn("final_metrics", result)
        self.assertIn("best_hypothesis", result)

    def test_end_to_end_analytical_diagnosis(self):
        self.env.inject_outage_fault(failed_cell="cell_2")
        prompt = "Diagnose network anomaly: why is cell_2 not serving any traffic?"
        result = self.orchestrator.run_pipeline(prompt)

        self.assertEqual(result["task_mode"], "ANALYTICAL_DIAGNOSIS")
        self.assertEqual(result["simulations_used"], 0)
        self.assertIn("root_cause_category", result)
        self.assertIn("final_answer", result)

if __name__ == "__main__":
    unittest.main()
