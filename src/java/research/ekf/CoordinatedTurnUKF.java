package research.ekf;

public final class CoordinatedTurnUKF {
    private static final int STATE_SIZE = 5;
    private static final int SIGMA_COUNT = 2 * STATE_SIZE + 1;
    private static final double SIGMA_SCALE = STATE_SIZE;
    private static final double SIDE_WEIGHT = 1.0 / (2.0 * STATE_SIZE);
    private static final double CENTER_COVARIANCE_WEIGHT = 2.0;
    private static final double GATE_THRESHOLD_SQ = 6.25;
    private static final double MEASUREMENT_VARIANCE = 0.09;
    private static final double MAX_TURN_RATE = 4.0;

    private final double dt;
    private final double[] state = {0.0, 0.0, 2.0, 0.0, 0.0};
    private final double[][] covariance = diagonal(
        new double[] {0.1, 0.1, 0.5, 0.3, 0.2}
    );
    private final double[] processVariance = {0.002, 0.002, 0.01, 0.025, 0.08};
    private double lastTime;
    private boolean initialized;
    private boolean lastGated;

    public CoordinatedTurnUKF(double dt) {
        if (!Double.isFinite(dt) || dt <= 0.0) {
            throw new IllegalArgumentException("The time step must be positive and finite.");
        }
        this.dt = dt;
    }

    public double[] step(double[] measurement, double time) {
        requirePosition(measurement);
        if (!Double.isFinite(time)) {
            throw new IllegalArgumentException("The time value must be finite.");
        }
        lastGated = false;
        if (!initialized) {
            state[0] = measurement[0];
            state[1] = measurement[1];
            initialized = true;
            lastTime = time;
            return position();
        }

        double elapsed = time - lastTime;
        lastTime = time;
        if (!Double.isFinite(elapsed) || elapsed <= 0.0) {
            elapsed = dt;
        }
        elapsed = Math.min(elapsed, dt * 4.0);

        double[][] sigmaPoints = sigmaPoints(state, covariance);
        double[][] predictedSigmaPoints = new double[SIGMA_COUNT][STATE_SIZE];
        for (int i = 0; i < SIGMA_COUNT; i++) {
            predictedSigmaPoints[i] = propagate(sigmaPoints[i], elapsed);
        }
        double[] predictedState = weightedStateMean(predictedSigmaPoints);
        double[][] predictedCovariance = weightedStateCovariance(
            predictedSigmaPoints,
            predictedState
        );
        for (int i = 0; i < STATE_SIZE; i++) {
            predictedCovariance[i][i] += processVariance[i];
        }
        symmetrize(predictedCovariance);

        double[] predictedMeasurement = new double[2];
        for (int i = 1; i < SIGMA_COUNT; i++) {
            predictedMeasurement[0] += SIDE_WEIGHT * predictedSigmaPoints[i][0];
            predictedMeasurement[1] += SIDE_WEIGHT * predictedSigmaPoints[i][1];
        }

        double s00 = MEASUREMENT_VARIANCE;
        double s01 = 0.0;
        double s11 = MEASUREMENT_VARIANCE;
        double[][] crossCovariance = new double[STATE_SIZE][2];
        for (int i = 0; i < SIGMA_COUNT; i++) {
            double weight = i == 0 ? CENTER_COVARIANCE_WEIGHT : SIDE_WEIGHT;
            double dx = predictedSigmaPoints[i][0] - predictedMeasurement[0];
            double dy = predictedSigmaPoints[i][1] - predictedMeasurement[1];
            double[] stateDelta = stateDifference(predictedSigmaPoints[i], predictedState);
            s00 += weight * dx * dx;
            s01 += weight * dx * dy;
            s11 += weight * dy * dy;
            for (int row = 0; row < STATE_SIZE; row++) {
                crossCovariance[row][0] += weight * stateDelta[row] * dx;
                crossCovariance[row][1] += weight * stateDelta[row] * dy;
            }
        }

        double innovationX = measurement[0] - predictedMeasurement[0];
        double innovationY = measurement[1] - predictedMeasurement[1];
        state[0] = predictedState[0];
        state[1] = predictedState[1];
        state[2] = predictedState[2];
        state[3] = predictedState[3];
        state[4] = predictedState[4];
        copyMatrix(predictedCovariance, covariance);

        if (innovationX * innovationX + innovationY * innovationY > GATE_THRESHOLD_SQ) {
            lastGated = true;
            return position();
        }

        double determinant = Math.max(1e-12, s00 * s11 - s01 * s01);
        double inverse00 = s11 / determinant;
        double inverse01 = -s01 / determinant;
        double inverse11 = s00 / determinant;
        double[][] gain = new double[STATE_SIZE][2];
        for (int row = 0; row < STATE_SIZE; row++) {
            gain[row][0] = crossCovariance[row][0] * inverse00
                + crossCovariance[row][1] * inverse01;
            gain[row][1] = crossCovariance[row][0] * inverse01
                + crossCovariance[row][1] * inverse11;
            state[row] += gain[row][0] * innovationX + gain[row][1] * innovationY;
        }
        state[3] = wrapAngle(state[3]);
        state[4] = Math.max(-MAX_TURN_RATE, Math.min(MAX_TURN_RATE, state[4]));

        for (int row = 0; row < STATE_SIZE; row++) {
            for (int column = 0; column < STATE_SIZE; column++) {
                covariance[row][column] = predictedCovariance[row][column]
                    - gain[row][0] * (
                        s00 * gain[column][0] + s01 * gain[column][1]
                    )
                    - gain[row][1] * (
                        s01 * gain[column][0] + s11 * gain[column][1]
                    );
            }
        }
        symmetrize(covariance);
        if (state[2] < 0.0) {
            state[2] = -state[2];
            state[3] = wrapAngle(state[3] + Math.PI);
            for (int i = 0; i < STATE_SIZE; i++) {
                covariance[2][i] *= -1.0;
                covariance[i][2] *= -1.0;
            }
        }
        return position();
    }

    public double[] predictPosition() {
        double[] predicted = propagate(state, dt);
        return new double[] {predicted[0], predicted[1]};
    }

    public boolean lastGated() {
        return lastGated;
    }

    public double[] state() {
        return state.clone();
    }

    private double[][] sigmaPoints(double[] mean, double[][] covarianceMatrix) {
        double[][] lower = cholesky(covarianceMatrix);
        double[][] points = new double[SIGMA_COUNT][STATE_SIZE];
        points[0] = mean.clone();
        double scale = Math.sqrt(SIGMA_SCALE);
        for (int column = 0; column < STATE_SIZE; column++) {
            for (int row = 0; row < STATE_SIZE; row++) {
                double offset = scale * lower[row][column];
                points[1 + column][row] = mean[row] + offset;
                points[1 + STATE_SIZE + column][row] = mean[row] - offset;
            }
            points[1 + column][3] = wrapAngle(points[1 + column][3]);
            points[1 + STATE_SIZE + column][3] =
                wrapAngle(points[1 + STATE_SIZE + column][3]);
        }
        return points;
    }

    private double[] weightedStateMean(double[][] points) {
        double[] mean = new double[STATE_SIZE];
        double sine = 0.0;
        double cosine = 0.0;
        for (int i = 1; i < SIGMA_COUNT; i++) {
            for (int j = 0; j < STATE_SIZE; j++) {
                if (j != 3) {
                    mean[j] += SIDE_WEIGHT * points[i][j];
                }
            }
            sine += SIDE_WEIGHT * Math.sin(points[i][3]);
            cosine += SIDE_WEIGHT * Math.cos(points[i][3]);
        }
        mean[3] = Math.atan2(sine, cosine);
        return mean;
    }

    private double[][] weightedStateCovariance(double[][] points, double[] mean) {
        double[][] result = new double[STATE_SIZE][STATE_SIZE];
        for (int i = 0; i < SIGMA_COUNT; i++) {
            double weight = i == 0 ? CENTER_COVARIANCE_WEIGHT : SIDE_WEIGHT;
            double[] delta = stateDifference(points[i], mean);
            for (int row = 0; row < STATE_SIZE; row++) {
                for (int column = 0; column < STATE_SIZE; column++) {
                    result[row][column] += weight * delta[row] * delta[column];
                }
            }
        }
        return result;
    }

    private double[] stateDifference(double[] left, double[] right) {
        double[] difference = new double[STATE_SIZE];
        for (int i = 0; i < STATE_SIZE; i++) {
            difference[i] = i == 3
                ? wrapAngle(left[i] - right[i])
                : left[i] - right[i];
        }
        return difference;
    }

    private static double[] propagate(double[] value, double elapsed) {
        double halfTurn = 0.5 * value[4] * elapsed;
        double sinc = Math.abs(halfTurn) < 1e-4
            ? 1.0 - halfTurn * halfTurn / 6.0
            : Math.sin(halfTurn) / halfTurn;
        double distance = value[2] * elapsed * sinc;
        double middleHeading = value[3] + halfTurn;
        double[] result = value.clone();
        result[0] += distance * Math.cos(middleHeading);
        result[1] += distance * Math.sin(middleHeading);
        result[3] = wrapAngle(value[3] + value[4] * elapsed);
        return result;
    }

    private static double[][] cholesky(double[][] matrix) {
        double[][] lower = new double[STATE_SIZE][STATE_SIZE];
        for (int row = 0; row < STATE_SIZE; row++) {
            for (int column = 0; column <= row; column++) {
                double value = matrix[row][column];
                for (int inner = 0; inner < column; inner++) {
                    value -= lower[row][inner] * lower[column][inner];
                }
                if (row == column) {
                    lower[row][column] = Math.sqrt(Math.max(value, 1e-10));
                } else {
                    lower[row][column] = value / lower[column][column];
                }
            }
        }
        return lower;
    }

    private static void symmetrize(double[][] matrix) {
        for (int row = 0; row < matrix.length; row++) {
            matrix[row][row] = Math.max(matrix[row][row], 1e-10);
            for (int column = row + 1; column < matrix.length; column++) {
                double average = 0.5 * (matrix[row][column] + matrix[column][row]);
                matrix[row][column] = average;
                matrix[column][row] = average;
            }
        }
    }

    private static double[][] diagonal(double[] values) {
        double[][] result = new double[values.length][values.length];
        for (int i = 0; i < values.length; i++) {
            result[i][i] = values[i];
        }
        return result;
    }

    private static void copyMatrix(double[][] source, double[][] destination) {
        for (int row = 0; row < source.length; row++) {
            System.arraycopy(source[row], 0, destination[row], 0, source[row].length);
        }
    }

    private static void requirePosition(double[] position) {
        if (position == null || position.length != 2
            || !Double.isFinite(position[0]) || !Double.isFinite(position[1])) {
            throw new IllegalArgumentException(
                "A position measurement must have two finite values."
            );
        }
    }

    private double[] position() {
        return new double[] {state[0], state[1]};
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
}
