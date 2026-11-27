package research.ekf;

import java.util.Random;

public final class EKFRegressionTests {
    private EKFRegressionTests() {}

    public static void main(String[] args) {
        testStandardFilterProducesFiniteEstimate();
        testOptimizedFilterInitializesFromMeasurement();
        testSingleOutlierIsRejected();
        testConsistentMeasurementsReacquireTrack();
        testHighNoiseIsSmoothed();
        testRepeatedTurnsRemainTrackable();
        testRoundedSquareTurnsImprovePositionError();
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

    private static void testSingleOutlierIsRejected() {
        OptimizedLightweightFilter filter = new OptimizedLightweightFilter(0.04);
        filter.step(new double[] {0.0, 0.0}, 0.0);
        filter.step(new double[] {0.08, 0.0}, 0.04);
        double[] state = filter.state();
        double[] prediction = {
            state[0] + state[2] * Math.cos(state[3]) * 0.04,
            state[1] + state[2] * Math.sin(state[3]) * 0.04
        };

        double[] estimate = filter.step(
            new double[] {prediction[0] + 8.0, prediction[1] - 5.0},
            0.08
        );
        require(close(estimate[0], prediction[0], 1e-10)
                && close(estimate[1], prediction[1], 1e-10),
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

            double[] state = filter.state();
            double[] prediction = {
                state[0] + state[2] * Math.cos(state[3]) * 0.04,
                state[1] + state[2] * Math.sin(state[3]) * 0.04
            };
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

    private static void testSnapshotIncludesRuntimeFields() {
        EKFComparison comparison = new EKFComparison();
        comparison.step();
        String liveSnapshot = comparison.snapshotJson();
        require(liveSnapshot.contains("\"standard_runtime_ms\":")
                && liveSnapshot.contains("\"optimized_runtime_ms\":"),
            "Live snapshots must expose both model runtime totals.");

        comparison.reset("Figure Eight", true);
        String benchmarkSnapshot = comparison.snapshotJson();
        require(benchmarkSnapshot.contains("\"standard_runtime_ms\":null")
                && benchmarkSnapshot.contains("\"optimized_runtime_ms\":null"),
            "Paper metrics must not invent cumulative runtime.");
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
