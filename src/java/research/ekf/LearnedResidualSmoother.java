package research.ekf;

public final class LearnedResidualSmoother {
    private static final int FEATURE_COUNT = 5;
    private static final double MAX_CORRECTION = 0.3;
    private static final double LEARNING_RATE = 0.08;

    private final double[][] weights = new double[2][FEATURE_COUNT];
    private double[] previousInnovation;
    private double[] previousSmoothed;
    private long sampleCount;
    private long lastInferenceNanos;
    private long lastTrainingNanos;

    public double[] step(
        double[] rawEstimate,
        double[] innovation,
        double[] groundTruth,
        double turnRate,
        boolean allowTraining
    ) {
        requirePosition(rawEstimate, "raw estimate");
        requirePosition(innovation, "innovation");
        requirePosition(groundTruth, "ground truth");
        if (!Double.isFinite(turnRate)) {
            throw new IllegalArgumentException("The turn rate must be finite.");
        }

        long inferenceStart = System.nanoTime();
        double[] features = features(innovation);
        double[] corrected = rawEstimate.clone();
        if (sampleCount >= FEATURE_COUNT) {
            for (int axis = 0; axis < 2; axis++) {
                double correction = 0.0;
                for (int i = 0; i < FEATURE_COUNT; i++) {
                    correction += weights[axis][i] * features[i];
                }
                correction = Math.max(
                    -MAX_CORRECTION,
                    Math.min(MAX_CORRECTION, correction)
                );
                corrected[axis] += correction;
            }
        }

        double[] result;
        if (previousSmoothed == null) {
            result = corrected;
        } else {
            double alpha = Math.abs(turnRate) >= 0.5 ? 0.86 : 0.55;
            result = new double[] {
                previousSmoothed[0] + alpha * (corrected[0] - previousSmoothed[0]),
                previousSmoothed[1] + alpha * (corrected[1] - previousSmoothed[1])
            };
        }
        lastInferenceNanos = System.nanoTime() - inferenceStart;

        long trainingStart = System.nanoTime();
        if (allowTraining) {
            train(features, rawEstimate, groundTruth);
        }
        lastTrainingNanos = System.nanoTime() - trainingStart;
        previousSmoothed = result.clone();
        previousInnovation = innovation.clone();
        sampleCount++;
        return result;
    }

    public long lastInferenceNanos() {
        return lastInferenceNanos;
    }

    public long lastTrainingNanos() {
        return lastTrainingNanos;
    }

    public long sampleCount() {
        return sampleCount;
    }

    private void train(double[] features, double[] estimate, double[] truth) {
        double featureNorm = 1.0;
        for (double feature : features) {
            featureNorm += feature * feature;
        }
        for (int axis = 0; axis < 2; axis++) {
            double prediction = 0.0;
            for (int i = 0; i < FEATURE_COUNT; i++) {
                prediction += weights[axis][i] * features[i];
            }
            double residual = truth[axis] - estimate[axis] - prediction;
            double step = LEARNING_RATE * residual / featureNorm;
            for (int i = 0; i < FEATURE_COUNT; i++) {
                weights[axis][i] = Math.max(
                    -0.75,
                    Math.min(0.75, weights[axis][i] + step * features[i])
                );
            }
        }
    }

    private double[] features(double[] innovation) {
        double[] prior = previousInnovation == null
            ? new double[] {0.0, 0.0}
            : previousInnovation;
        return new double[] {
            1.0,
            normalize(innovation[0]),
            normalize(innovation[1]),
            normalize(prior[0]),
            normalize(prior[1])
        };
    }

    private static double normalize(double value) {
        return Math.max(-1.0, Math.min(1.0, value / 2.5));
    }

    private static void requirePosition(double[] position, String name) {
        if (position == null || position.length != 2
            || !Double.isFinite(position[0]) || !Double.isFinite(position[1])) {
            throw new IllegalArgumentException(
                "The " + name + " must have two finite values."
            );
        }
    }
}
