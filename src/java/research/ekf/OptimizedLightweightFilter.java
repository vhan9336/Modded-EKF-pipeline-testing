package research.ekf;

import java.util.Arrays;

public final class OptimizedLightweightFilter {
    private static final double TURN_RATE_PROCESS_NOISE = 0.005;
    private static final double SHARP_TURN_PROCESS_NOISE = 0.08;
    private static final double INITIAL_TURN_RATE_VARIANCE = 2.0;
    private static final double TURN_ADAPTATION_START_VARIANCE = 0.08;
    private static final double TURN_ADAPTATION_END_VARIANCE = 0.18;
    private static final double MAX_TURN_RATE = 4.0;
    private static final double MANEUVER_TURN_RATE_THRESHOLD = 0.5;
    private static final double MIN_MANEUVER_TURN_RATE_THRESHOLD = 0.15;
    private static final double MANEUVER_HEADING_NOISE_INCREMENT = 0.02;
    private static final double MEASUREMENT_COVARIANCE_SCALE = 1.0;
    private static final double NOISE_ADAPTATION = 0.02;
    private static final double MIN_MEASUREMENT_VARIANCE = 0.01;
    private static final double MAX_MEASUREMENT_VARIANCE = 0.4;
    private static final double INITIAL_MEASUREMENT_VARIANCE = 0.08;
    private static final int REACQUIRE_AFTER = 3;
    private static final double MAX_REACQUIRE_STEP = 3.0;

    private final double dt;
    private final double[] state = {0.0, 0.0, 2.0, 0.0};
    private final double[][] processNoise = {
        {0.002, 0.0, 0.0, 0.0},
        {0.0, 0.002, 0.0, 0.0},
        {0.0, 0.0, 0.01, 0.0},
        {0.0, 0.0, 0.0, 0.02}
    };
    private final double[][] covariance = new double[4][4];
    private final double[] turnRateCovariance = new double[4];
    private double turnRate;
    private double turnRateVariance = INITIAL_TURN_RATE_VARIANCE;
    private double lastTime;
    private boolean initialized;
    private int rejectedSteps;
    private double[] lastRejectedMeasurement;
    private boolean lastReacquired;
    private double measurementVariance = INITIAL_MEASUREMENT_VARIANCE;
    private double previousInnovationX;
    private double previousInnovationY;
    private boolean hasPreviousInnovation;
    private double publishedX;
    private double publishedY;
    private boolean publicationInitialized;

    public OptimizedLightweightFilter(double dt) {
        this.dt = dt;
        for (int i = 0; i < covariance.length; i++) {
            covariance[i][i] = 0.1;
        }
    }

    public double[] step(double[] measurement, double time) {
        requirePosition(measurement);
        lastReacquired = false;
        if (!initialized) {
            state[0] = measurement[0];
            state[1] = measurement[1];
            publishedX = state[0];
            publishedY = state[1];
            publicationInitialized = true;
            initialized = true;
            lastTime = time;
            return position();
        }

        double elapsed = time - lastTime;
        lastTime = time;
        if (elapsed <= 0.0) {
            elapsed = dt;
        }

        double turnConfidence = turnConfidence();
        double maneuverThreshold = MANEUVER_TURN_RATE_THRESHOLD
            - (MANEUVER_TURN_RATE_THRESHOLD - MIN_MANEUVER_TURN_RATE_THRESHOLD)
                * turnConfidence;
        boolean maneuvering = Math.abs(turnRate) > maneuverThreshold;
        double headingProcessNoise = maneuvering
            ? processNoise[3][3] + MANEUVER_HEADING_NOISE_INCREMENT
            : processNoise[3][3];
        double measurementNoiseScale = maneuvering ? 1.5 : MEASUREMENT_COVARIANCE_SCALE;

        double px = state[0];
        double py = state[1];
        double speed = state[2];
        double heading = state[3];
        double halfTurn = 0.5 * turnRate * dt;
        double halfTurnSquared = halfTurn * halfTurn;
        double sinc = sinc(halfTurn, halfTurnSquared);

        double p00 = covariance[0][0];
        double p01 = covariance[0][1];
        double p02 = covariance[0][2];
        double p03 = covariance[0][3];
        double p11 = covariance[1][1];
        double p12 = covariance[1][2];
        double p13 = covariance[1][3];
        double p22 = covariance[2][2];
        double p23 = covariance[2][3];
        double p33 = covariance[3][3];

        double p03TurnRate = turnRateCovariance[0];
        double p13TurnRate = turnRateCovariance[1];
        double p23TurnRate = turnRateCovariance[2];
        double p33TurnRate = turnRateCovariance[3];
        double pathScale = dt * sinc;
        double meanAngle = heading + halfTurn;
        double stepX = pathScale * Math.cos(meanAngle);
        double stepY = pathScale * Math.sin(meanAngle);
        double deltaX = speed * stepX;
        double deltaY = speed * stepY;

        state[0] = px + deltaX;
        state[1] = py + deltaY;
        state[2] = speed;
        state[3] = wrapAngle(heading + turnRate * dt);

        double derivativeScale = 0.5 * dt * speed * dt;
        double sincDerivative = sincDerivative(halfTurn, halfTurnSquared);
        double turnRateDerivativeX = derivativeScale
            * (sincDerivative * Math.cos(meanAngle) - sinc * Math.sin(meanAngle));
        double turnRateDerivativeY = derivativeScale
            * (sincDerivative * Math.sin(meanAngle) + sinc * Math.cos(meanAngle));
        double f03 = -deltaY;
        double f13 = deltaX;
        double f02 = stepX;
        double f12 = stepY;
        double predictedXTurnCovariance = p03TurnRate
            + f02 * p23TurnRate + f03 * p33TurnRate;
        double predictedYTurnCovariance = p13TurnRate
            + f12 * p23TurnRate + f13 * p33TurnRate;
        double predictedHeadingTurnCovariance = p33TurnRate;
        double turnProcessNoise = Math.abs(turnRate) > 2.0
            ? SHARP_TURN_PROCESS_NOISE
            : TURN_RATE_PROCESS_NOISE;
        double predictedTurnRateVariance = turnRateVariance + turnProcessNoise;
        double scaledTurnRateVariance = turnRateVariance;

        double n00 = p00 + 2.0 * f02 * p02 + 2.0 * f03 * p03
            + f02 * f02 * p22 + 2.0 * f02 * f03 * p23 + f03 * f03 * p33
            + processNoise[0][0];
        double n01 = p01 + f12 * p02 + f13 * p03 + f02 * p12 + f03 * p13
            + f02 * f12 * p22 + (f02 * f13 + f03 * f12) * p23 + f03 * f13 * p33;
        double n02 = p02 + f02 * p22 + f03 * p23;
        double n03 = p03 + f02 * p23 + f03 * p33;
        double n11 = p11 + 2.0 * f12 * p12 + 2.0 * f13 * p13
            + f12 * f12 * p22 + 2.0 * f12 * f13 * p23 + f13 * f13 * p33
            + processNoise[1][1];
        double n12 = p12 + f12 * p22 + f13 * p23;
        double n13 = p13 + f12 * p23 + f13 * p33;
        double n22 = p22 + processNoise[2][2];
        double n23 = p23;
        double n33 = p33 + headingProcessNoise + dt * dt * scaledTurnRateVariance
            + 2.0 * dt * p33TurnRate;
        n00 += 2.0 * predictedXTurnCovariance * turnRateDerivativeX
            + turnRateDerivativeX * turnRateDerivativeX * scaledTurnRateVariance;
        n01 += predictedXTurnCovariance * turnRateDerivativeY
            + turnRateDerivativeX * predictedYTurnCovariance
            + turnRateDerivativeX * turnRateDerivativeY * scaledTurnRateVariance;
        n02 += turnRateDerivativeX * p23TurnRate;
        n03 += predictedXTurnCovariance * dt
            + turnRateDerivativeX * p33TurnRate
            + turnRateDerivativeX * dt * scaledTurnRateVariance;
        n11 += 2.0 * predictedYTurnCovariance * turnRateDerivativeY
            + turnRateDerivativeY * turnRateDerivativeY * scaledTurnRateVariance;
        n12 += turnRateDerivativeY * p23TurnRate;
        n13 += predictedYTurnCovariance * dt
            + turnRateDerivativeY * p33TurnRate
            + turnRateDerivativeY * dt * scaledTurnRateVariance;
        n23 += p23TurnRate * dt;
        setSymmetricCovariance(n00, n01, n02, n03, n11, n12, n13, n22, n23, n33);

        turnRateCovariance[0] = predictedXTurnCovariance
            + turnRateDerivativeX * scaledTurnRateVariance;
        turnRateCovariance[1] = predictedYTurnCovariance
            + turnRateDerivativeY * scaledTurnRateVariance;
        turnRateCovariance[2] = p23TurnRate;
        turnRateCovariance[3] = predictedHeadingTurnCovariance;
        turnRateVariance = predictedTurnRateVariance;

        double y0 = measurement[0] - state[0];
        double y1 = measurement[1] - state[1];
        if (y0 * y0 + y1 * y1 > 6.25) {
            int consecutive = 1;
            if (lastRejectedMeasurement != null) {
                double dx = measurement[0] - lastRejectedMeasurement[0];
                double dy = measurement[1] - lastRejectedMeasurement[1];
                if (dx * dx + dy * dy <= MAX_REACQUIRE_STEP * MAX_REACQUIRE_STEP) {
                    consecutive = rejectedSteps + 1;
                }
            }
            rejectedSteps = consecutive;
            lastRejectedMeasurement = measurement.clone();
            if (rejectedSteps >= REACQUIRE_AFTER) {
                state[0] = measurement[0];
                state[1] = measurement[1];
                for (double[] row : covariance) {
                    Arrays.fill(row, 0.0);
                }
                covariance[0][0] = Math.max(
                    measurementVariance,
                    MIN_MEASUREMENT_VARIANCE
                );
                covariance[1][1] = covariance[0][0];
                covariance[2][2] = 0.25;
                covariance[3][3] = 0.25;
                Arrays.fill(turnRateCovariance, 0.0);
                turnRateVariance = 0.25;
                rejectedSteps = 0;
                lastRejectedMeasurement = null;
                hasPreviousInnovation = false;
                lastReacquired = true;
                publishedX = state[0];
                publishedY = state[1];
            }
            return lastReacquired ? position() : smoothPosition();
        }

        rejectedSteps = 0;
        lastRejectedMeasurement = null;
        double observedVariance = 0.5
            * (y0 * y0 + y1 * y1 - covariance[0][0] - covariance[1][1]);
        observedVariance = Math.max(
            MIN_MEASUREMENT_VARIANCE,
            Math.min(MAX_MEASUREMENT_VARIANCE, observedVariance)
        );
        measurementVariance += NOISE_ADAPTATION
            * (observedVariance - measurementVariance);

        double effectiveMeasurementVariance = measurementVariance * measurementNoiseScale;
        double s00 = covariance[0][0] + effectiveMeasurementVariance;
        double s01 = covariance[0][1];
        double s10 = covariance[1][0];
        double s11 = covariance[1][1] + effectiveMeasurementVariance;
        double determinant = s00 * s11 - s01 * s10;
        double inverseDeterminant = 1.0 / (
            Math.abs(determinant) >= 1e-9 ? determinant : 1e-9
        );

        double inverse00 = s11 * inverseDeterminant;
        double inverse01 = -s01 * inverseDeterminant;
        double inverse10 = -s10 * inverseDeterminant;
        double inverse11 = s00 * inverseDeterminant;

        double k00 = covariance[0][0] * inverse00 + covariance[0][1] * inverse10;
        double k01 = covariance[0][0] * inverse01 + covariance[0][1] * inverse11;
        double k10 = covariance[1][0] * inverse00 + covariance[1][1] * inverse10;
        double k11 = covariance[1][0] * inverse01 + covariance[1][1] * inverse11;
        double k20 = covariance[2][0] * inverse00 + covariance[2][1] * inverse10;
        double k21 = covariance[2][0] * inverse01 + covariance[2][1] * inverse11;
        double k30 = covariance[3][0] * inverse00 + covariance[3][1] * inverse10;
        double k31 = covariance[3][0] * inverse01 + covariance[3][1] * inverse11;
        double k40 = turnRateCovariance[0] * inverse00
            + turnRateCovariance[1] * inverse10;
        double k41 = turnRateCovariance[0] * inverse01
            + turnRateCovariance[1] * inverse11;

        double positionInnovationX = y0;
        double positionInnovationY = y1;
        state[0] += k00 * positionInnovationX + k01 * positionInnovationY;
        state[1] += k10 * positionInnovationX + k11 * positionInnovationY;
        state[2] += k20 * y0 + k21 * y1;
        double headingCorrection = k30 * y0 + k31 * y1;
        state[3] += headingCorrection;
        turnRate += k40 * y0 + k41 * y1;
        turnRate = Math.max(-MAX_TURN_RATE, Math.min(MAX_TURN_RATE, turnRate));
        previousInnovationX = y0;
        previousInnovationY = y1;
        hasPreviousInnovation = true;

        double oldP00 = covariance[0][0];
        double oldP01 = covariance[0][1];
        double oldP02 = covariance[0][2];
        double oldP03 = covariance[0][3];
        double oldP10 = covariance[1][0];
        double oldP11 = covariance[1][1];
        double oldP12 = covariance[1][2];
        double oldP13 = covariance[1][3];
        double oldP22 = covariance[2][2];
        double oldP23 = covariance[2][3];
        double oldP33 = covariance[3][3];
        double oldP0TurnRate = turnRateCovariance[0];
        double oldP1TurnRate = turnRateCovariance[1];
        double oldP2TurnRate = turnRateCovariance[2];
        double oldP3TurnRate = turnRateCovariance[3];
        double oldTurnRateVariance = turnRateVariance;

        n00 = oldP00 - k00 * oldP00 - k01 * oldP10;
        n01 = oldP01 - k00 * oldP01 - k01 * oldP11;
        n02 = oldP02 - k00 * oldP02 - k01 * oldP12;
        n03 = oldP03 - k00 * oldP03 - k01 * oldP13;
        n11 = oldP11 - k10 * oldP01 - k11 * oldP11;
        n12 = oldP12 - k10 * oldP02 - k11 * oldP12;
        n13 = oldP13 - k10 * oldP03 - k11 * oldP13;
        n22 = oldP22 - k20 * oldP02 - k21 * oldP12;
        n23 = oldP23 - k20 * oldP03 - k21 * oldP13;
        n33 = oldP33 - k30 * oldP03 - k31 * oldP13;
        setSymmetricCovariance(n00, n01, n02, n03, n11, n12, n13, n22, n23, n33);
        turnRateCovariance[0] = oldP0TurnRate
            - k00 * oldP0TurnRate - k01 * oldP1TurnRate;
        turnRateCovariance[1] = oldP1TurnRate
            - k10 * oldP0TurnRate - k11 * oldP1TurnRate;
        turnRateCovariance[2] = oldP2TurnRate
            - k20 * oldP0TurnRate - k21 * oldP1TurnRate;
        turnRateCovariance[3] = oldP3TurnRate
            - k30 * oldP0TurnRate - k31 * oldP1TurnRate;
        turnRateVariance = Math.max(
            1e-10,
            oldTurnRateVariance - k40 * oldP0TurnRate - k41 * oldP1TurnRate
        );

        if (state[2] < 0.0) {
            state[2] = -state[2];
            state[3] += Math.PI;
            for (int i = 0; i < covariance.length; i++) {
                covariance[2][i] *= -1.0;
            }
            for (int i = 0; i < covariance.length; i++) {
                covariance[i][2] *= -1.0;
            }
            turnRateCovariance[2] *= -1.0;
        }
        state[3] = wrapAngle(state[3]);
        return smoothPosition();
    }

    public void setInitialPosition(double[] position) {
        requirePosition(position);
        if (initialized) {
            throw new IllegalStateException("The filter has already been initialized.");
        }
        state[0] = position[0];
        state[1] = position[1];
    }

    public double[] state() {
        return state.clone();
    }

    public double[] predictPosition() {
        double halfTurn = 0.5 * turnRate * dt;
        double halfTurnSquared = halfTurn * halfTurn;
        double sinc = sinc(halfTurn, halfTurnSquared);
        double meanAngle = state[3] + halfTurn;
        double distance = state[2] * dt * sinc;
        return new double[] {
            state[0] + distance * Math.cos(meanAngle),
            state[1] + distance * Math.sin(meanAngle)
        };
    }

    public boolean lastReacquired() {
        return lastReacquired;
    }

    public double turnRate() {
        return turnRate;
    }

    private void setSymmetricCovariance(
        double n00,
        double n01,
        double n02,
        double n03,
        double n11,
        double n12,
        double n13,
        double n22,
        double n23,
        double n33
    ) {
        covariance[0][0] = n00;
        covariance[0][1] = n01;
        covariance[1][0] = n01;
        covariance[0][2] = n02;
        covariance[2][0] = n02;
        covariance[0][3] = n03;
        covariance[3][0] = n03;
        covariance[1][1] = n11;
        covariance[1][2] = n12;
        covariance[2][1] = n12;
        covariance[1][3] = n13;
        covariance[3][1] = n13;
        covariance[2][2] = n22;
        covariance[2][3] = n23;
        covariance[3][2] = n23;
        covariance[3][3] = n33;
    }

    private double[] position() {
        return publicationInitialized
            ? new double[] {publishedX, publishedY}
            : new double[] {state[0], state[1]};
    }

    private double[] smoothPosition() {
        double alpha = 0.5;
        if (!publicationInitialized) {
            publishedX = state[0];
            publishedY = state[1];
            publicationInitialized = true;
            return position();
        }

        publishedX += alpha * (state[0] - publishedX);
        publishedY += alpha * (state[1] - publishedY);

        double compensationTime = dt * (1.0 - alpha);
        double halfTurn = 0.5 * turnRate * compensationTime;
        double halfTurnSquared = halfTurn * halfTurn;
        double distance = state[2] * compensationTime * sinc(halfTurn, halfTurnSquared);
        double midHeading = state[3] + halfTurn;
        publishedX += distance * Math.cos(midHeading);
        publishedY += distance * Math.sin(midHeading);
        return position();
    }

    private static void requirePosition(double[] position) {
        if (position == null || position.length != 2) {
            throw new IllegalArgumentException("A position measurement must have two values.");
        }
    }

    private static double wrapAngle(double angle) {
        if (angle > Math.PI) {
            return angle - 2.0 * Math.PI;
        }
        if (angle < -Math.PI) {
            return angle + 2.0 * Math.PI;
        }
        return angle;
    }

    private static double sinc(double value, double squared) {
        if (Math.abs(value) < 0.1) {
            return 1.0 - squared / 6.0 + squared * squared / 120.0;
        }
        return Math.sin(value) / value;
    }

    private static double sincDerivative(double value, double squared) {
        if (Math.abs(value) < 0.1) {
            return value * (-1.0 / 3.0 + squared / 30.0 - squared * squared / 840.0);
        }
        return (value * Math.cos(value) - Math.sin(value)) / squared;
    }

    private double turnConfidence() {
        double confidence = (TURN_ADAPTATION_END_VARIANCE - measurementVariance)
            / (TURN_ADAPTATION_END_VARIANCE - TURN_ADAPTATION_START_VARIANCE);
        return Math.max(0.0, Math.min(1.0, confidence));
    }
}
