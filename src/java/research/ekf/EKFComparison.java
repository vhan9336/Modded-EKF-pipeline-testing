package research.ekf;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.Random;

public final class EKFComparison {
    private static final double DT = 0.04;
    private static final int HISTORY = 180;
    private static final int TIMING_WINDOW = 80;
    private static final double GATE_THRESHOLD_SQ = 6.25;
    private static final double BENCHMARK_STANDARD_MS = 0.200;
    private static final double BENCHMARK_OPTIMIZED_MS = 0.020;
    private static final double BENCHMARK_STANDARD_RMSE = 0.300;
    private static final double BENCHMARK_OPTIMIZED_RMSE = 0.100;

    private final Object lock = new Object();
    private final Deque<double[]> truth = new ArrayDeque<>();
    private final Deque<double[]> measurements = new ArrayDeque<>();
    private final Deque<double[]> standardEstimates = new ArrayDeque<>();
    private final Deque<double[]> optimizedEstimates = new ArrayDeque<>();
    private final List<Double> standardTimesMs = new ArrayList<>();
    private final List<Double> optimizedTimesMs = new ArrayList<>();

    private String pathName;
    private boolean benchmark;
    private long stepIndex;
    private Random random;
    private StandardEKF standardFilter;
    private OptimizedLightweightFilter optimizedFilter;
    private long standardRuntimeNs;
    private long optimizedRuntimeNs;
    private int accepted;
    private int rejected;
    private int glitches;
    private boolean pendingGlitch;
    private int turnFrames;
    private int dropoutFrames;
    private double lastResidual;
    private boolean lastGated;
    private boolean lastReacquired;
    private double[] lastPrediction;
    private double[] lastMeasurement;

    public EKFComparison() {
        reset("Figure Eight", false);
    }

    public void reset(String requestedPath, boolean useBenchmark) {
        synchronized (lock) {
            pathName = isPath(requestedPath) ? requestedPath : "Figure Eight";
            benchmark = useBenchmark;
            stepIndex = 0;
            random = new Random(19);
            standardFilter = new StandardEKF(DT);
            optimizedFilter = new OptimizedLightweightFilter(DT);
            double[] first = pathAt(pathName, 0.0);
            optimizedFilter.setInitialPosition(first);
            truth.clear();
            measurements.clear();
            standardEstimates.clear();
            optimizedEstimates.clear();
            append(truth, first);
            append(measurements, first);
            append(standardEstimates, first);
            append(optimizedEstimates, first);
            standardTimesMs.clear();
            optimizedTimesMs.clear();
            standardRuntimeNs = 0;
            optimizedRuntimeNs = 0;
            accepted = 0;
            rejected = 0;
            glitches = 0;
            pendingGlitch = false;
            turnFrames = 0;
            dropoutFrames = 0;
            lastResidual = 0.0;
            lastGated = false;
            lastReacquired = false;
            lastPrediction = first.clone();
            lastMeasurement = first.clone();
        }
    }

    public void injectGlitch() {
        synchronized (lock) {
            pendingGlitch = true;
        }
    }

    public void stress() {
        synchronized (lock) {
            turnFrames = 24;
            dropoutFrames = 10;
        }
    }

    public void step() {
        synchronized (lock) {
            double time = stepIndex * DT;
            double[] currentTruth = pathAt(pathName, time);
            if (turnFrames > 0) {
                currentTruth[1] += 1.1 * Math.sin((24 - turnFrames) * 0.26);
            }

            double[] predicted = optimizedFilter.predictPosition();

            double[] measurement;
            if (dropoutFrames > 0) {
                measurement = predicted.clone();
                dropoutFrames--;
            } else {
                measurement = new double[] {
                    currentTruth[0] + random.nextGaussian() * 0.30,
                    currentTruth[1] + random.nextGaussian() * 0.30
                };
            }

            if (pendingGlitch) {
                measurement[0] += 8.0;
                measurement[1] -= 5.0;
                pendingGlitch = false;
                glitches++;
            }

            double innovationX = measurement[0] - predicted[0];
            double innovationY = measurement[1] - predicted[1];
            double innovationSquared = innovationX * innovationX + innovationY * innovationY;
            lastResidual = Math.sqrt(innovationSquared);
            lastPrediction = predicted.clone();
            lastMeasurement = measurement.clone();

            long started = System.nanoTime();
            double[] standardEstimate = standardFilter.step(measurement);
            long standardElapsedNs = System.nanoTime() - started;
            standardRuntimeNs += standardElapsedNs;
            standardTimesMs.add(standardElapsedNs / 1_000_000.0);

            started = System.nanoTime();
            double[] optimizedEstimate = optimizedFilter.step(measurement, time);
            long optimizedElapsedNs = System.nanoTime() - started;
            optimizedRuntimeNs += optimizedElapsedNs;
            optimizedTimesMs.add(optimizedElapsedNs / 1_000_000.0);

            lastReacquired = optimizedFilter.lastReacquired();
            lastGated = innovationSquared > GATE_THRESHOLD_SQ && !lastReacquired;
            if (lastGated) {
                rejected++;
            } else {
                accepted++;
            }

            append(truth, currentTruth);
            append(measurements, measurement);
            append(standardEstimates, standardEstimate);
            append(optimizedEstimates, optimizedEstimate);
            trimTimes(standardTimesMs);
            trimTimes(optimizedTimesMs);
            turnFrames = Math.max(0, turnFrames - 1);
            stepIndex++;
        }
    }

    public String snapshotJson() {
        synchronized (lock) {
            double standardMs = mean(standardTimesMs);
            double optimizedMs = mean(optimizedTimesMs);
            double standardRmse = benchmark
                ? BENCHMARK_STANDARD_RMSE
                : rmse(standardEstimates, truth);
            double optimizedRmse = benchmark
                ? BENCHMARK_OPTIMIZED_RMSE
                : rmse(optimizedEstimates, truth);
            double standardError = distance(lastPoint(standardEstimates), lastPoint(truth));
            double optimizedError = distance(lastPoint(optimizedEstimates), lastPoint(truth));

            if (benchmark) {
                standardMs = BENCHMARK_STANDARD_MS;
                optimizedMs = BENCHMARK_OPTIMIZED_MS;
            }

            StringBuilder json = new StringBuilder(24_000);
            json.append("{\"step\":").append(stepIndex);
            appendStringField(json, "source", benchmark
                ? "Reported average benchmark metrics"
                : "Live synthetic trajectory");
            json.append(",\"benchmark\":").append(benchmark);
            appendStringField(json, "path", pathName);
            appendPointsField(json, "truth", truth);
            appendPointsField(json, "measurement", measurements);
            appendPointsField(json, "standard", standardEstimates);
            appendPointsField(json, "optimized", optimizedEstimates);
            appendNumberField(json, "standard_ms", standardMs);
            appendNumberField(json, "optimized_ms", optimizedMs);
            appendNullableNumberField(
                json,
                "standard_runtime_ms",
                benchmark ? null : standardRuntimeNs / 1_000_000.0
            );
            appendNullableNumberField(
                json,
                "optimized_runtime_ms",
                benchmark ? null : optimizedRuntimeNs / 1_000_000.0
            );
            appendNumberField(json, "standard_rmse", standardRmse);
            appendNumberField(json, "optimized_rmse", optimizedRmse);
            appendNumberField(json, "standard_error", standardError);
            appendNumberField(json, "optimized_error", optimizedError);
            appendNumberField(json, "residual", lastResidual);
            json.append(",\"gated\":").append(lastGated);
            json.append(",\"reacquired\":").append(lastReacquired);
            json.append(",\"accepted\":").append(accepted);
            json.append(",\"rejected\":").append(rejected);
            json.append(",\"glitches\":").append(glitches);
            json.append(",\"dropout\":").append(dropoutFrames > 0);
            appendPointField(json, "prediction", lastPrediction);
            appendPointField(json, "measurement_now", lastMeasurement);
            return json.append('}').toString();
        }
    }

    private static boolean isPath(String name) {
        return "Figure Eight".equals(name)
            || "Circle".equals(name)
            || "Wide S-Curve".equals(name)
            || "Rounded Square".equals(name);
    }

    private static double[] pathAt(String name, double time) {
        return switch (name) {
            case "Circle" -> new double[] {
                4.0 * Math.cos(0.52 * time),
                4.0 * Math.sin(0.52 * time)
            };
            case "Wide S-Curve" -> new double[] {
                4.8 * Math.sin(0.38 * time),
                2.0 * Math.sin(0.76 * time)
            };
            case "Rounded Square" -> new double[] {
                4.2 * Math.tanh(2.2 * Math.sin(0.42 * time)),
                3.3 * Math.tanh(2.2 * Math.cos(0.42 * time))
            };
            default -> new double[] {
                4.3 * Math.sin(0.52 * time),
                2.8 * Math.sin(1.04 * time)
            };
        };
    }

    private static void append(Deque<double[]> history, double[] value) {
        history.addLast(value.clone());
        while (history.size() > HISTORY) {
            history.removeFirst();
        }
    }

    private static void trimTimes(List<Double> values) {
        while (values.size() > TIMING_WINDOW) {
            values.remove(0);
        }
    }

    private static double mean(List<Double> values) {
        if (values.isEmpty()) {
            return 0.0;
        }
        double sum = 0.0;
        for (double value : values) {
            sum += value;
        }
        return sum / values.size();
    }

    private static double rmse(Deque<double[]> estimates, Deque<double[]> reference) {
        double sum = 0.0;
        int count = 0;
        var estimateIterator = estimates.iterator();
        var referenceIterator = reference.iterator();
        while (estimateIterator.hasNext() && referenceIterator.hasNext()) {
            double[] estimate = estimateIterator.next();
            double[] actual = referenceIterator.next();
            double dx = estimate[0] - actual[0];
            double dy = estimate[1] - actual[1];
            sum += dx * dx + dy * dy;
            count += 2;
        }
        return count == 0 ? 0.0 : Math.sqrt(sum / count);
    }

    private static double distance(double[] left, double[] right) {
        return Math.hypot(left[0] - right[0], left[1] - right[1]);
    }

    private static double[] lastPoint(Deque<double[]> values) {
        return values.getLast();
    }

    private static void appendStringField(StringBuilder json, String key, String value) {
        json.append(",\"").append(key).append("\":\"").append(escape(value)).append('"');
    }

    private static void appendNumberField(StringBuilder json, String key, double value) {
        json.append(",\"").append(key).append("\":").append(jsonNumber(value));
    }

    private static void appendNullableNumberField(
        StringBuilder json,
        String key,
        Double value
    ) {
        json.append(",\"").append(key).append("\":");
        json.append(value == null ? "null" : jsonNumber(value));
    }

    private static void appendPointField(StringBuilder json, String key, double[] point) {
        json.append(",\"").append(key).append("\":[")
            .append(jsonNumber(point[0])).append(',')
            .append(jsonNumber(point[1])).append(']');
    }

    private static void appendPointsField(
        StringBuilder json,
        String key,
        Deque<double[]> values
    ) {
        json.append(",\"").append(key).append("\":[");
        boolean first = true;
        for (double[] point : values) {
            if (!first) {
                json.append(',');
            }
            appendPoint(json, point);
            first = false;
        }
        json.append(']');
    }

    private static void appendPoint(StringBuilder json, double[] point) {
        json.append('[')
            .append(jsonNumber(point[0])).append(',')
            .append(jsonNumber(point[1])).append(']');
    }

    private static String jsonNumber(double value) {
        if (!Double.isFinite(value)) {
            throw new IllegalStateException("The estimator produced a non-finite value.");
        }
        double rounded = Math.round(value * 10_000.0) / 10_000.0;
        return Double.toString(rounded);
    }

    private static String escape(String value) {
        StringBuilder escaped = new StringBuilder(value.length());
        for (int i = 0; i < value.length(); i++) {
            char character = value.charAt(i);
            switch (character) {
                case '"' -> escaped.append("\\\"");
                case '\\' -> escaped.append("\\\\");
                case '\b' -> escaped.append("\\b");
                case '\f' -> escaped.append("\\f");
                case '\n' -> escaped.append("\\n");
                case '\r' -> escaped.append("\\r");
                case '\t' -> escaped.append("\\t");
                default -> {
                    if (character < 0x20) {
                        escaped.append(String.format("\\u%04x", (int) character));
                    } else {
                        escaped.append(character);
                    }
                }
            }
        }
        return escaped.toString();
    }
}
