import unittest
from unittest.mock import patch

from src.ekf_web import EKFComparison


class EKFComparisonRuntimeTests(unittest.TestCase):
    def test_runtime_sums_model_calls_since_reset(self) -> None:
        comparison = EKFComparison()
        clock_values = [1000, 3000, 4000, 7000, 8000, 11000, 13000, 18000]

        with patch(
            "src.ekf_web.time.perf_counter_ns",
            side_effect=clock_values,
        ):
            comparison.step()
            comparison.step()

        state = comparison.snapshot()
        self.assertEqual(state["standard_runtime_ms"], 0.005)
        self.assertEqual(state["optimized_runtime_ms"], 0.008)
        self.assertEqual(state["standard_ms"], 0.0025)
        self.assertEqual(state["optimized_ms"], 0.004)

        comparison.reset()
        reset_state = comparison.snapshot()
        self.assertEqual(reset_state["standard_runtime_ms"], 0.0)
        self.assertEqual(reset_state["optimized_runtime_ms"], 0.0)

    def test_paper_metrics_do_not_invent_total_runtime(self) -> None:
        comparison = EKFComparison()
        comparison.reset(benchmark=True)

        state = comparison.snapshot()

        self.assertIsNone(state["standard_runtime_ms"])
        self.assertIsNone(state["optimized_runtime_ms"])
        self.assertEqual(state["standard_ms"], 0.0457)
        self.assertEqual(state["optimized_ms"], 0.0271)


if __name__ == "__main__":
    unittest.main()
