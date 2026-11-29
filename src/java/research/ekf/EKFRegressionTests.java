package research.ekf;

import java.util.Random;

public final class EKFRegressionTests {
    private EKFRegressionTests() {}

    public static void main(String[] args) {
        testStandardFilterProducesFiniteEstimate();
        testOptimizedFilterInitializesFromMeasurement();
        testOptimizedPredictionMatchesStepDynamics();
        testSingleOutlierIsRejected();
        testConsistentMeasurementsReacquireTrack();
        testHighNoiseIsSmoothed();
        testRepeatedTurnsRemainTrackable();
        testRoundedSquareTurnsImprovePositionError();
        testOptimizedAccuracyAndJitterBeatStandardAcrossPaths();
        testTurnAwareFilterOutperformsUkfOnGentleCurves();
        testCoordinatedTurnUkfTracksCurvesAndRejectsOutliers();
        testLearnedSmootherReducesTrajectoryJitter();
        testModelsRemainStableDuringRepeatedStressTurns();
        testSnapshotIncludesRuntimeFields();
        System.out.println("Java EKF regression tests passed.");
    }

    private static void testStandardFilterProducesFiniteEstimate() {
        StandardEKF filter = new StandardEKF(0.04);
        double[] estimate = filter.step(new double[] {1.0, -2.0});
        require(Double.isFinite(estimate[0]) && Double.isFinite(estimate[1]),
            "The standard filter must return finite positions.");
    }

    private static void testOptimizedFilterInitializesFromMeasurement() {
        OptimizedLightweightFilter filter = new OptimizedLightweightFilter(0.04);
        double[] measurement = {4.0, 0.0};
        double[] estimate = filter.step(measurement, 0.0);
        require(estimate[0] == measurement[0] && estimate[1] == measurement[1],
            "The first measurement must initialize the optimized filter.");
    }

    private static void testOptimizedPredictionMatchesStepDynamics() {
        OptimizedLightweightFilter filter = new OptimizedLightweightFilter(0.04);
        filter.step(new double[] {0.0, 0.0}, 0.0);
        double[] expected = filter.predictPosition();
        filter.step(expected, 0.04);
        require(close(filter.state()[0], expected[0], 1e-12)
                && close(filter.state()[1], expected[1], 1e-12),
            "The public prediction must match the optimized filter's turn model.");
    }

    private static void testSingleOutlierIsRejected() {
        OptimizedLightweightFilter filter = new OptimizedLightweightFilter(0.04);
        filter.step(new double[] {0.0, 0.0}, 0.0);
        filter.step(new double[] {0.08, 0.0}, 0.04);
        double[] prediction = filter.predictPosition();

        filter.step(
            new double[] {prediction[0] + 8.0, prediction[1] - 5.0},
            0.08
        );
        double[] stateAfterOutlier = filter.state();
        require(close(stateAfterOutlier[0], prediction[0], 1e-10)
                && close(stateAfterOutlier[1], prediction[1], 1e-10),
            "A single large outlier must be rejected.");
    }

    private static void testConsistentMeasurementsReacquireTrack() {
        OptimizedLightweightFilter filter = new OptimizedLightweightFilter(0.04);
        filter.step(new double[] {0.0, 0.0}, 0.0);

        for (int index = 1; index <= 3; index++) {
            double[] measurement = {10.0 + 0.08 * (index - 1), 0.0};
            double[] estimate = filter.step(measurement, index * 0.04);
            if (index < 3) {
                require(!filter.lastReacquired(),
                    "The filter must wait for consistent rejected measurements.");
            } else {
                require(filter.lastReacquired(),
                    "The filter must reacquire after three consistent measurements.");
                require(estimate[0] == measurement[0] && estimate[1] == measurement[1],
                    "Reacquisition must use the current measurement.");
            }
        }
    }

    private static void testHighNoiseIsSmoothed() {
        OptimizedLightweightFilter filter = new OptimizedLightweightFilter(0.04);
        Random random = new Random(42);
        double[] previousEstimate = null;
        double[] previousMeasurement = null;
        double[] previousTruth = null;
        double estimateJitter = 0.0;
        double measurementJitter = 0.0;
        int samples = 0;

        for (int index = 0; index < 1000; index++) {
            double time = index * 0.04;
            double[] truth = {
                4.0 * Math.cos(0.52 * time),
                4.0 * Math.sin(0.52 * time)
            };
            double[] measurement = {
                truth[0] + random.nextGaussian() * 0.6,
                truth[1] + random.nextGaussian() * 0.6
            };
            double[] estimate = filter.step(measurement, time);
            if (previousEstimate != null) {
                estimateJitter += errorChange(
                    estimate, previousEstimate, truth, previousTruth
                );
                measurementJitter += errorChange(
                    measurement, previousMeasurement, truth, previousTruth
                );
                samples++;
            }
            previousEstimate = estimate;
            previousMeasurement = measurement;
            previousTruth = truth;
        }

        require(estimateJitter / samples < 0.6 * measurementJitter / samples,
            "The optimized filter must smooth high measurement noise.");
    }

    private static void testRepeatedTurnsRemainTrackable() {
        OptimizedLightweightFilter filter = new OptimizedLightweightFilter(0.04);
        Random random = new Random(19);
        double[] truthState = {0.0, 0.0, 2.0, 0.0};
        double[] target = {5.0, 4.0};
        int turnFrames = 0;
        int dropoutFrames = 0;
        double squaredError = 0.0;

        for (int index = 0; index < 1200; index++) {
            if (index % 30 == 0) {
                turnFrames = 24;
                dropoutFrames = 10;
            }

            double dx = target[0] - truthState[0];
            double dy = target[1] - truthState[1];
            double distance = Math.hypot(dx, dy);
            double desiredHeading = distance < 0.08
                ? truthState[3]
                : Math.atan2(dy, dx);
            double headingError = wrapAngle(desiredHeading - truthState[3]);
            double maxTurnRate = turnFrames > 0 ? 3.8 : 1.8;
            double turnRate = clamp(headingError / 0.04, -maxTurnRate, maxTurnRate);
            if (turnFrames > 0) {
                turnRate = maxTurnRate;
            }

            double speed = clamp(distance * 1.4, 0.25, 2.8);
            truthState[3] += turnRate * 0.04;
            truthState[0] += speed * Math.cos(truthState[3]) * 0.04;
            truthState[1] += speed * Math.sin(truthState[3]) * 0.04;
            truthState[2] = speed;
            double[] truth = {truthState[0], truthState[1]};

            double[] prediction = filter.predictPosition();
            double[] measurement;
            if (dropoutFrames > 0) {
                measurement = prediction;
                dropoutFrames--;
            } else {
                measurement = new double[] {
                    truth[0] + random.nextGaussian() * 0.30,
                    truth[1] + random.nextGaussian() * 0.30
                };
            }

            double[] estimate = filter.step(measurement, index * 0.04);
            double errorX = estimate[0] - truth[0];
            double errorY = estimate[1] - truth[1];
            squaredError += errorX * errorX + errorY * errorY;
            turnFrames = Math.max(0, turnFrames - 1);
        }

        double rmse = Math.sqrt(squaredError / (1200.0 * 2.0));
        require(rmse < 0.45, "Repeated turns and dropouts must remain trackable.");
        require(Double.isFinite(filter.turnRate())
                && Math.abs(filter.turnRate()) <= 4.0,
            "The estimated turn rate must remain finite and bounded.");
    }

    private static void testRoundedSquareTurnsImprovePositionError() {
        EKFComparison comparison = new EKFComparison();
        comparison.reset("Rounded Square", false);
        for (int index = 0; index < 1000; index++) {
            comparison.step();
        }

        String snapshot = comparison.snapshotJson();
        double standardRmse = jsonNumber(snapshot, "standard_rmse");
        double optimizedRmse = jsonNumber(snapshot, "optimized_rmse");
        require(optimizedRmse < standardRmse,
            "The optimized filter must track sharp rounded-square turns better; got "
                + optimizedRmse + " vs. " + standardRmse + ".");
    }

    private static void testOptimizedAccuracyAndJitterBeatStandardAcrossPaths() {
        for (String path : new String[] {
            "Figure Eight", "Circle", "Wide S-Curve", "Rounded Square"
        }) {
            EKFComparison comparison = new EKFComparison();
            comparison.reset(path, false);
            for (int index = 0; index < 1000; index++) {
                comparison.step();
            }

            String snapshot = comparison.snapshotJson();
            double standardRmse = jsonNumber(snapshot, "standard_rmse");
            double optimizedRmse = jsonNumber(snapshot, "optimized_rmse");
            double standardJitter = jsonNumber(snapshot, "standard_jitter");
            double optimizedJitter = jsonNumber(snapshot, "optimized_jitter");
            require(optimizedRmse < standardRmse,
                "Optimized EKF must improve RMSE over standard EKF on " + path + ".");
            require(optimizedJitter < standardJitter,
                "Optimized EKF must reduce jitter versus standard EKF on " + path + ".");
        }
    }

    private static void testTurnAwareFilterOutperformsUkfOnGentleCurves() {
        for (String path : new String[] {"Circle", "Wide S-Curve"}) {
            EKFComparison comparison = new EKFComparison();
            comparison.reset(path, false);
            for (int index = 0; index < 1000; index++) {
                comparison.step();
            }

            String snapshot = comparison.snapshotJson();
            require(jsonNumber(snapshot, "optimized_rmse")
                    < jsonNumber(snapshot, "ukf_rmse"),
                "The optimized filter must improve UKF RMSE on " + path + ".");
            require(jsonNumber(snapshot, "optimized_jitter")
                    < jsonNumber(snapshot, "ukf_jitter"),
                "The optimized filter must reduce UKF jitter on " + path + ".");
        }
    }

    private static void testCoordinatedTurnUkfTracksCurvesAndRejectsOutliers() {
        CoordinatedTurnUKF filter = new CoordinatedTurnUKF(0.04);
        Random random = new Random(42);
        double squaredError = 0.0;
        int samples = 1000;

        for (int index = 0; index < samples; index++) {
                double time = index * 0.04;
                double[] truth = {
                    4.0 * Math.cos(0.52 * time),
                    4.0 * Math.sin(0.52 * time)
                };
                double[] measurement = {
                    truth[0] + random.nextGaussian() * 0.30,
                    truth[1] + random.nextGaussian() * 0.30
                };
                double[] estimate = filter.step(measurement, time);
                require(Double.isFinite(estimate[0]) && Double.isFinite(estimate[1]),
                    "The UKF must keep curved-path estimates finite.");
                for (double value : filter.state()) {
                    require(Double.isFinite(value), "The UKF state must remain finite.");
                }
                double errorX = estimate[0] - truth[0];
                double errorY = estimate[1] - truth[1];
                squaredError += errorX * errorX + errorY * errorY;
        }
        require(Math.sqrt(squaredError / (samples * 2.0)) < 0.55,
                "The coordinated-turn UKF must track a noisy curved path.");

        CoordinatedTurnUKF gatedFilter = new CoordinatedTurnUKF(0.04);
        gatedFilter.step(new double[] {0.0, 0.0}, 0.0);
        gatedFilter.step(new double[] {0.08, 0.0}, 0.04);
        double[] prediction = gatedFilter.predictPosition();
        double[] estimate = gatedFilter.step(new double[] {8.0, -5.0}, 0.08);
        require(gatedFilter.lastGated()
                    && close(estimate[0], prediction[0], 0.05)
                    && close(estimate[1], prediction[1], 0.05),
                "The UKF must reject a single implausible position measurement.");
    }

    private static void testLearnedSmootherReducesTrajectoryJitter() {
        OptimizedLightweightFilter filter = new OptimizedLightweightFilter(0.04);
        LearnedResidualSmoother smoother = new LearnedResidualSmoother();
        Random random = new Random(73);
        double[] previousTruth = null;
        double[] previousRaw = null;
        double[] previousSmoothed = null;
        double rawJitter = 0.0;
        double smoothedJitter = 0.0;
        double rawSquaredError = 0.0;
        double smoothedSquaredError = 0.0;
        int samples = 0;

        for (int index = 0; index < 1000; index++) {
                double time = index * 0.04;
                double[] truth = {
                    4.0 * Math.cos(0.52 * time),
                    4.0 * Math.sin(0.52 * time)
                };
                double[] measurement = {
                    truth[0] + random.nextGaussian() * 0.60,
                    truth[1] + random.nextGaussian() * 0.60
                };
                double[] prediction = filter.predictPosition();
                double[] estimate = filter.step(measurement, time);
                double[] innovation = {
                    measurement[0] - prediction[0],
                    measurement[1] - prediction[1]
                };
                double[] smoothed = smoother.step(
                    estimate,
                    innovation,
                    truth,
                    filter.turnRate(),
                    true
                );

                double rawErrorX = estimate[0] - truth[0];
                double rawErrorY = estimate[1] - truth[1];
                double smoothErrorX = smoothed[0] - truth[0];
                double smoothErrorY = smoothed[1] - truth[1];
                rawSquaredError += rawErrorX * rawErrorX + rawErrorY * rawErrorY;
                smoothedSquaredError += smoothErrorX * smoothErrorX + smoothErrorY * smoothErrorY;

                if (previousTruth != null) {
                    rawJitter += errorChange(estimate, previousRaw, truth, previousTruth);
                    smoothedJitter += errorChange(
                        smoothed, previousSmoothed, truth, previousTruth
                    );
                    samples++;
                }
                previousTruth = truth;
                previousRaw = estimate;
                previousSmoothed = smoothed;
        }

        double rawRmse = Math.sqrt(rawSquaredError / 2000.0);
        double smoothedRmse = Math.sqrt(smoothedSquaredError / 2000.0);
        require(smoothedJitter < rawJitter,
                "The learned smoother must reduce trajectory jitter.");
        require(smoothedRmse <= rawRmse * 1.15,
                "The learned smoother must preserve tracking accuracy.");
        require(samples == 999 && smoother.sampleCount() == 1000,
                "The smoother must advance once per input sample.");
    }

    private static void testModelsRemainStableDuringRepeatedStressTurns() {
        EKFComparison comparison = new EKFComparison();
        comparison.reset("Rounded Square", false);
        for (int index = 0; index < 6000; index++) {
                if (index % 75 == 0) {
                    comparison.stress();
                }
                comparison.step();
        }

        String snapshot = comparison.snapshotJson();
        double optimizedRmse = jsonNumber(snapshot, "optimized_rmse");
        double ukfRmse = jsonNumber(snapshot, "ukf_rmse");
        double smoothedRmse = jsonNumber(snapshot, "smoothed_rmse");
        require(ukfRmse < 0.8,
                "The UKF must remain stable through repeated rounded-square stress turns.");
        require(smoothedRmse <= optimizedRmse,
                "The learned smoother must preserve or improve accuracy through stress turns.");
    }

    private static void testSnapshotIncludesRuntimeFields() {
        EKFComparison comparison = new EKFComparison();
        comparison.step();
        String liveSnapshot = comparison.snapshotJson();
        require(liveSnapshot.contains("\"standard_runtime_ms\":")
                    && liveSnapshot.contains("\"optimized_runtime_ms\":")
                    && liveSnapshot.contains("\"ukf_runtime_ms\":")
                    && liveSnapshot.contains("\"standard_jitter\":")
                    && liveSnapshot.contains("\"optimized_jitter\":")
                    && liveSnapshot.contains("\"smoother_inference_ms\":")
                    && liveSnapshot.contains("\"ukf\":[")
                    && liveSnapshot.contains("\"smoothed\":["),
                "Live snapshots must expose all model histories and separate timing totals.");

        comparison.reset("Figure Eight", true);
        String benchmarkSnapshot = comparison.snapshotJson();
        require(benchmarkSnapshot.contains("\"standard_runtime_ms\":null")
                && benchmarkSnapshot.contains("\"optimized_runtime_ms\":null"),
            "Paper metrics must not invent cumulative runtime.");
        require(benchmarkSnapshot.contains("\"ukf_ms\":")
                && benchmarkSnapshot.contains("\"smoother_ms\":"),
            "The rolling leaderboard must retain live UKF and smoother measurements.");
    }

    private static double errorChange(
        double[] currentEstimate,
        double[] previousEstimate,
        double[] currentTruth,
        double[] previousTruth
    ) {
        double dx = (currentEstimate[0] - previousEstimate[0])
            - (currentTruth[0] - previousTruth[0]);
        double dy = (currentEstimate[1] - previousEstimate[1])
            - (currentTruth[1] - previousTruth[1]);
        return Math.hypot(dx, dy);
    }

    private static double wrapAngle(double angle) {
        while (angle > Math.PI) {
            angle -= 2.0 * Math.PI;
        }
        while (angle < -Math.PI) {
            angle += 2.0 * Math.PI;
        }
        return angle;
    }

    private static double clamp(double value, double minimum, double maximum) {
        return Math.max(minimum, Math.min(maximum, value));
    }

    private static boolean close(double left, double right, double tolerance) {
        return Math.abs(left - right) <= tolerance;
    }

    private static double jsonNumber(String json, String key) {
        String marker = "\"" + key + "\":";
        int start = json.indexOf(marker);
        require(start >= 0, "The snapshot must contain " + key + ".");
        start += marker.length();
        int end = start;
        while (end < json.length()) {
            char character = json.charAt(end);
            if (!Character.isDigit(character) && character != '.' && character != '-') {
                break;
            }
            end++;
        }
        return Double.parseDouble(json.substring(start, end));
    }

    private static void require(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message);
        }
    }
}
