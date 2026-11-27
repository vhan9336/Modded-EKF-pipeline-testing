package research.ekf;

public final class StandardEKF {
    private final double[][] transition;
    private final double[][] processNoise;
    private final double[][] observation;
    private final double[][] measurementNoise;
    private final double[][] identity;
    private double[] state = new double[4];
    private double[][] covariance;

    public StandardEKF(double dt) {
        transition = new double[][] {
            {1.0, 0.0, dt, 0.0},
            {0.0, 1.0, 0.0, dt},
            {0.0, 0.0, 1.0, 0.0},
            {0.0, 0.0, 0.0, 1.0}
        };
        processNoise = diagonal(4, 0.01);
        observation = new double[][] {
            {1.0, 0.0, 0.0, 0.0},
            {0.0, 1.0, 0.0, 0.0}
        };
        measurementNoise = diagonal(2, 0.5);
        identity = identity(4);
        covariance = diagonal(4, 1.0);
    }

    public double[] step(double[] measurement) {
        requirePosition(measurement);

        state = multiply(transition, state);
        covariance = add(
            multiply(multiply(transition, covariance), transpose(transition)),
            processNoise
        );

        double[][] observationTranspose = transpose(observation);
        double[][] innovationCovariance = add(
            multiply(multiply(observation, covariance), observationTranspose),
            measurementNoise
        );
        double[][] gain = multiply(
            multiply(covariance, observationTranspose),
            inverse(innovationCovariance)
        );

        double[] predictedMeasurement = multiply(observation, state);
        double[] innovation = {
            measurement[0] - predictedMeasurement[0],
            measurement[1] - predictedMeasurement[1]
        };
        state = add(state, multiply(gain, innovation));
        covariance = multiply(
            subtract(identity, multiply(gain, observation)),
            covariance
        );

        return new double[] {state[0], state[1]};
    }

    private static void requirePosition(double[] position) {
        if (position == null || position.length != 2) {
            throw new IllegalArgumentException("A position measurement must have two values.");
        }
    }

    private static double[][] diagonal(int size, double value) {
        double[][] result = new double[size][size];
        for (int i = 0; i < size; i++) {
            result[i][i] = value;
        }
        return result;
    }

    private static double[][] identity(int size) {
        return diagonal(size, 1.0);
    }

    private static double[][] transpose(double[][] matrix) {
        double[][] result = new double[matrix[0].length][matrix.length];
        for (int row = 0; row < matrix.length; row++) {
            for (int column = 0; column < matrix[row].length; column++) {
                result[column][row] = matrix[row][column];
            }
        }
        return result;
    }

    private static double[][] multiply(double[][] left, double[][] right) {
        double[][] result = new double[left.length][right[0].length];
        for (int row = 0; row < left.length; row++) {
            for (int column = 0; column < right[0].length; column++) {
                for (int inner = 0; inner < right.length; inner++) {
                    result[row][column] += left[row][inner] * right[inner][column];
                }
            }
        }
        return result;
    }

    private static double[] multiply(double[][] matrix, double[] vector) {
        double[] result = new double[matrix.length];
        for (int row = 0; row < matrix.length; row++) {
            for (int column = 0; column < vector.length; column++) {
                result[row] += matrix[row][column] * vector[column];
            }
        }
        return result;
    }

    private static double[][] add(double[][] left, double[][] right) {
        double[][] result = new double[left.length][left[0].length];
        for (int row = 0; row < left.length; row++) {
            for (int column = 0; column < left[row].length; column++) {
                result[row][column] = left[row][column] + right[row][column];
            }
        }
        return result;
    }

    private static double[][] subtract(double[][] left, double[][] right) {
        double[][] result = new double[left.length][left[0].length];
        for (int row = 0; row < left.length; row++) {
            for (int column = 0; column < left[row].length; column++) {
                result[row][column] = left[row][column] - right[row][column];
            }
        }
        return result;
    }

    private static double[] add(double[] left, double[] right) {
        double[] result = new double[left.length];
        for (int i = 0; i < left.length; i++) {
            result[i] = left[i] + right[i];
        }
        return result;
    }

    private static double[][] inverse(double[][] matrix) {
        int size = matrix.length;
        double[][] augmented = new double[size][size * 2];
        for (int row = 0; row < size; row++) {
            System.arraycopy(matrix[row], 0, augmented[row], 0, size);
            augmented[row][size + row] = 1.0;
        }

        for (int column = 0; column < size; column++) {
            int pivotRow = column;
            for (int row = column + 1; row < size; row++) {
                if (Math.abs(augmented[row][column])
                    > Math.abs(augmented[pivotRow][column])) {
                    pivotRow = row;
                }
            }
            if (Math.abs(augmented[pivotRow][column]) < 1e-12) {
                throw new IllegalStateException("Innovation covariance is singular.");
            }

            double[] swap = augmented[column];
            augmented[column] = augmented[pivotRow];
            augmented[pivotRow] = swap;

            double pivot = augmented[column][column];
            for (int j = 0; j < size * 2; j++) {
                augmented[column][j] /= pivot;
            }

            for (int row = 0; row < size; row++) {
                if (row == column) {
                    continue;
                }
                double factor = augmented[row][column];
                for (int j = 0; j < size * 2; j++) {
                    augmented[row][j] -= factor * augmented[column][j];
                }
            }
        }

        double[][] result = new double[size][size];
        for (int row = 0; row < size; row++) {
            System.arraycopy(augmented[row], size, result[row], 0, size);
        }
        return result;
    }
}
