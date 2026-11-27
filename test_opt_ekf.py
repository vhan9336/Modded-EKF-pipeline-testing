import unittest

import numpy as np

from src.ekf_web import EKFComparison
from src.models.OptEKF import OptimizedLightweightFilter


class OptimizedFilterTests(unittest.TestCase):
    def test_initial_measurement_sets_position(self) -> None:
        filter_ = OptimizedLightweightFilter(dt=0.04)
        first_position = np.array([4.0, 0.0])

        estimate = filter_.step(first_position, 0.0)

        np.testing.assert_array_equal(estimate, first_position)

    def test_constant_turn_prediction_follows_circular_arc(self) -> None:
        filter_ = OptimizedLightweightFilter(dt=0.04)
        filter_.step(np.array([0.0, 0.0]), 0.0)
        filter_.x[2] = 2.0
        filter_.omega = 3.0
        angle = filter_.omega * filter_.dt
        expected = np.array([
            2.0 / filter_.omega * np.sin(angle),
            2.0 / filter_.omega * (1.0 - np.cos(angle)),
        ])

        np.testing.assert_allclose(filter_.predict_position(), expected, atol=1e-12)
        estimate = filter_.step(expected, filter_.dt)

        np.testing.assert_allclose(estimate, expected, atol=1e-10)

    def test_single_large_outlier_is_rejected(self) -> None:
        filter_ = OptimizedLightweightFilter(dt=0.04)
        filter_.step(np.array([0.0, 0.0]), 0.0)
        filter_.step(np.array([0.08, 0.0]), 0.04)
        px, py, velocity, heading = filter_.x
        predicted = np.array([
            px + velocity * np.cos(heading) * filter_.dt,
            py + velocity * np.sin(heading) * filter_.dt,
        ])

        estimate = filter_.step(predicted + np.array([8.0, -5.0]), 0.08)

        np.testing.assert_allclose(estimate, predicted)

    def test_reacquires_after_consistent_rejected_measurements(self) -> None:
        filter_ = OptimizedLightweightFilter(dt=0.04)
        filter_.step(np.array([0.0, 0.0]), 0.0)
        filter_.x[:2] += np.array([12.0, -8.0])
        filter_.omega = 3.0

        for index in range(1, filter_.REACQUIRE_AFTER):
            estimate = filter_.step(
                np.array([2.0 * filter_.dt * index, 0.0]),
                index * filter_.dt,
            )
            self.assertFalse(filter_.last_reacquired)
            self.assertGreater(estimate[0], 10.0)

        measurement = np.array([2.0 * filter_.dt * filter_.REACQUIRE_AFTER, 0.0])
        estimate = filter_.step(
            measurement, filter_.REACQUIRE_AFTER * filter_.dt
        )

        self.assertTrue(filter_.last_reacquired)
        np.testing.assert_array_equal(estimate, measurement)
        np.testing.assert_allclose(np.diag(filter_.P), [filter_.R_val, filter_.R_val, 0.25, 0.25])

        for index in range(filter_.REACQUIRE_AFTER + 1, 104):
            measurement = np.array([2.0 * filter_.dt * index, 0.0])
            estimate = filter_.step(measurement, index * filter_.dt)
            self.assertLess(float(np.linalg.norm(estimate - measurement)), 0.5)

    def test_high_noise_is_smoothed_and_variance_adapts(self) -> None:
        filter_ = OptimizedLightweightFilter(dt=0.04)
        reference_filter = OptimizedLightweightFilter(dt=0.04)
        reference_filter.Q[3, 3] = 0.03
        reference_filter.MANEUVER_HEADING_NOISE_INCREMENT = 0.0
        reference_filter.MEASUREMENT_COVARIANCE_SCALE = 1.0
        rng = np.random.default_rng(42)
        previous_estimate = previous_measurement = previous_truth = None
        previous_reference_estimate = None
        estimate_jitter = []
        reference_jitter = []
        measurement_jitter = []
        estimate_errors = []
        reference_errors = []

        for index in range(1000):
            t = index * filter_.dt
            truth = np.array([4.0 * np.cos(0.52 * t), 4.0 * np.sin(0.52 * t)])
            measurement = truth + rng.normal(0.0, 0.6, size=2)
            estimate = filter_.step(measurement, t)
            reference_estimate = reference_filter.step(measurement, t)
            estimate_errors.append(float(np.linalg.norm(estimate - truth)))
            reference_errors.append(
                float(np.linalg.norm(reference_estimate - truth))
            )
            if previous_estimate is not None:
                estimate_jitter.append(float(np.linalg.norm(
                    (estimate - previous_estimate) - (truth - previous_truth)
                )))
                reference_jitter.append(float(np.linalg.norm(
                    (reference_estimate - previous_reference_estimate)
                    - (truth - previous_truth)
                )))
                measurement_jitter.append(float(np.linalg.norm(
                    (measurement - previous_measurement) - (truth - previous_truth)
                )))
            previous_estimate = estimate
            previous_reference_estimate = reference_estimate
            previous_measurement = measurement
            previous_truth = truth

        self.assertGreater(filter_.R_val, 0.08)
        self.assertLess(filter_.R_val, filter_.MAX_MEASUREMENT_VARIANCE)
        self.assertLess(np.mean(estimate_jitter), 0.6 * np.mean(measurement_jitter))
        self.assertLess(np.mean(estimate_jitter), 0.96 * np.mean(reference_jitter))
        self.assertLessEqual(
            np.sqrt(np.mean(np.square(estimate_errors))),
            1.03 * np.sqrt(np.mean(np.square(reference_errors))),
        )

    def test_smoothing_tuning_reduces_jitter_without_accuracy_regression(self) -> None:
        filter_ = OptimizedLightweightFilter(dt=0.04)
        reference_filter = OptimizedLightweightFilter(dt=0.04)
        reference_filter.MEASUREMENT_COVARIANCE_SCALE = 1.6
        rng = np.random.default_rng(42)
        previous_estimate = previous_reference_estimate = None
        previous_truth = None
        estimate_jitter = []
        reference_jitter = []
        estimate_errors = []
        reference_errors = []

        for index in range(1000):
            time = index * filter_.dt
            truth = np.array([
                4.0 * np.cos(0.52 * time),
                4.0 * np.sin(0.52 * time),
            ])
            measurement = truth + rng.normal(0.0, 0.6, size=2)
            estimate = filter_.step(measurement, time)
            reference_estimate = reference_filter.step(measurement, time)
            estimate_errors.append(float(np.linalg.norm(estimate - truth)))
            reference_errors.append(
                float(np.linalg.norm(reference_estimate - truth))
            )

            if previous_estimate is not None:
                truth_delta = truth - previous_truth
                estimate_jitter.append(float(np.linalg.norm(
                    (estimate - previous_estimate) - truth_delta
                )))
                reference_jitter.append(float(np.linalg.norm(
                    (reference_estimate - previous_reference_estimate)
                    - truth_delta
                )))

            previous_estimate = estimate
            previous_reference_estimate = reference_estimate
            previous_truth = truth

        self.assertLess(np.mean(estimate_jitter), 0.97 * np.mean(reference_jitter))
        self.assertLessEqual(
            np.sqrt(np.mean(np.square(estimate_errors))),
            1.03 * np.sqrt(np.mean(np.square(reference_errors))),
        )

    def test_repeated_turns_and_dropouts_remain_trackable(self) -> None:
        filter_ = OptimizedLightweightFilter(dt=0.04)
        reference_filter = OptimizedLightweightFilter(dt=0.04)
        reference_filter.Q[3, 3] = 0.03
        reference_filter.MANEUVER_HEADING_NOISE_INCREMENT = 0.0
        reference_filter.MEASUREMENT_COVARIANCE_SCALE = 1.0
        rng = np.random.default_rng(19)
        truth_state = np.array([0.0, 0.0, 2.0, 0.0])
        target = np.array([5.0, 4.0])
        turn_frames = 0
        dropout_frames = 0
        errors = []
        reference_errors = []

        for index in range(1200):
            if index % 30 == 0:
                turn_frames = 24
                dropout_frames = 10

            px, py, _, heading = truth_state
            delta = target - truth_state[:2]
            distance = float(np.linalg.norm(delta))
            desired_heading = heading if distance < 0.08 else float(np.arctan2(delta[1], delta[0]))
            heading_error = (desired_heading - heading + np.pi) % (2 * np.pi) - np.pi
            max_turn_rate = 3.8 if turn_frames else 1.8
            turn_rate = float(np.clip(heading_error / filter_.dt, -max_turn_rate, max_turn_rate))
            if turn_frames:
                turn_rate = max_turn_rate

            speed = float(np.clip(distance * 1.4, 0.25, 2.8))
            heading += turn_rate * filter_.dt
            px += speed * np.cos(heading) * filter_.dt
            py += speed * np.sin(heading) * filter_.dt
            truth_state = np.array([px, py, speed, heading])
            truth = truth_state[:2].copy()

            prediction = filter_.predict_position()
            reference_prediction = reference_filter.predict_position()
            if dropout_frames:
                measurement = prediction
                reference_measurement = reference_prediction
                dropout_frames -= 1
            else:
                measurement = truth + rng.normal(0.0, 0.30, size=2)
                reference_measurement = measurement

            estimate = filter_.step(measurement, index * filter_.dt)
            errors.append(float(np.linalg.norm(estimate - truth)))
            reference_estimate = reference_filter.step(
                reference_measurement, index * reference_filter.dt
            )
            reference_errors.append(
                float(np.linalg.norm(reference_estimate - truth))
            )
            turn_frames = max(0, turn_frames - 1)

        rmse = float(np.sqrt(np.mean(np.square(errors))))
        reference_rmse = float(np.sqrt(np.mean(np.square(reference_errors))))
        self.assertLess(rmse, 0.45)
        # Stronger smoothing accepts a bounded RMSE tradeoff against the previous tuning.
        self.assertLessEqual(rmse, 1.04 * reference_rmse)
        self.assertGreaterEqual(filter_.x[2], 0.0)
        self.assertLessEqual(abs(filter_.omega), filter_.MAX_TURN_RATE)
        self.assertTrue(np.isfinite(filter_.x).all())
        self.assertTrue(np.isfinite(filter_.P).all())
        np.testing.assert_allclose(filter_.P, filter_.P.T, atol=1e-10)

    def test_noise_confidence_adaptation_reduces_rounded_square_error(self) -> None:
        def rounded_square_rmse(maximum_gain: float) -> float:
            comparison = EKFComparison()
            comparison.reset("Rounded Square")
            comparison.optimized_filter.MAX_TURN_RATE_ADAPTATION = maximum_gain
            if maximum_gain == OptimizedLightweightFilter.TURN_RATE_ADAPTATION:
                comparison.optimized_filter.MIN_MANEUVER_TURN_RATE_THRESHOLD = (
                    comparison.optimized_filter.MANEUVER_TURN_RATE_THRESHOLD
                )
            errors = []
            for _ in range(1000):
                comparison.step()
                errors.append(float(np.linalg.norm(
                    comparison.optimized[-1] - comparison.truth[-1]
                )))
            return float(np.sqrt(np.mean(np.square(errors))))

        baseline_rmse = rounded_square_rmse(
            OptimizedLightweightFilter.TURN_RATE_ADAPTATION
        )
        adaptive_rmse = rounded_square_rmse(
            OptimizedLightweightFilter.MAX_TURN_RATE_ADAPTATION
        )

        self.assertLess(adaptive_rmse, 0.95 * baseline_rmse)


if __name__ == "__main__":
    unittest.main()
