import numpy as np

class OptimizedLightweightFilter:
    TURN_RATE_ADAPTATION = 0.02
    MAX_TURN_RATE_ADAPTATION = 0.2
    TURN_ADAPTATION_START_VARIANCE = 0.08
    TURN_ADAPTATION_END_VARIANCE = 0.18
    MAX_TURN_RATE = 4.0
    MANEUVER_TURN_RATE_THRESHOLD = 0.5
    MIN_MANEUVER_TURN_RATE_THRESHOLD = 0.15
    MANEUVER_HEADING_NOISE_INCREMENT = 0.02
    MEASUREMENT_COVARIANCE_SCALE = 6.0
    NOISE_ADAPTATION = 0.02
    MIN_MEASUREMENT_VARIANCE = 0.01
    MAX_MEASUREMENT_VARIANCE = 0.4
    INITIAL_MEASUREMENT_VARIANCE = 0.08
    REACQUIRE_AFTER = 3
    MAX_REACQUIRE_STEP = 3.0

    def __init__(self, dt=0.01):
        self.dt = dt
        # State: [px, py, v, theta]
        self.x = np.array([0.0, 0.0, 2.0, 0.0])
        self.P = np.eye(4) * 0.1
        self.omega = 0.0
        self._initialized = False
        self.last_t = None
        self._rejected_steps = 0
        self._last_rejected_measurement = None
        self.last_reacquired = False

        # Covariances
        self.Q = np.diag([0.002, 0.002, 0.01, 0.02])
        self.R_val = self.INITIAL_MEASUREMENT_VARIANCE

    @staticmethod
    def _arc_motion(speed, heading, turn_rate, dt):
        half_turn = 0.5 * turn_rate * dt
        half_turn_sq = half_turn * half_turn
        if abs(half_turn) < 0.1:
            sinc = 1.0 - half_turn_sq / 6.0 + half_turn_sq * half_turn_sq / 120.0
        else:
            sinc = np.sin(half_turn) / half_turn
        mid_heading = heading + half_turn
        step_x = dt * sinc * np.cos(mid_heading)
        step_y = dt * sinc * np.sin(mid_heading)
        return speed * step_x, speed * step_y, step_x, step_y

    def predict_position(self):
        px, py, speed, heading = self.x
        delta_x, delta_y, _, _ = self._arc_motion(
            speed, heading, self.omega, self.dt
        )
        return np.array([px + delta_x, py + delta_y])

    def _turn_confidence(self):
        confidence = (
            self.TURN_ADAPTATION_END_VARIANCE - self.R_val
        ) / (
            self.TURN_ADAPTATION_END_VARIANCE
            - self.TURN_ADAPTATION_START_VARIANCE
        )
        return min(1.0, max(0.0, confidence))

    def step(self, z, t):
        dt = self.dt
        self.last_reacquired = False
        if not self._initialized:
            self.x[:2] = z
            self._initialized = True
            self.last_t = t
            return self.x[:2].copy()

        elapsed = dt if self.last_t is None else t - self.last_t
        self.last_t = t
        if elapsed <= 0.0:
            elapsed = dt

        turn_confidence = self._turn_confidence()
        maneuver_threshold = self.MANEUVER_TURN_RATE_THRESHOLD - (
            self.MANEUVER_TURN_RATE_THRESHOLD
            - self.MIN_MANEUVER_TURN_RATE_THRESHOLD
        ) * turn_confidence
        maneuvering = abs(self.omega) > maneuver_threshold
        if maneuvering:
            heading_process_noise = (
                self.Q[3, 3] + self.MANEUVER_HEADING_NOISE_INCREMENT
            )
            measurement_noise_scale = 1.0
        else:
            heading_process_noise = self.Q[3, 3]
            measurement_noise_scale = self.MEASUREMENT_COVARIANCE_SCALE
        px, py, v, theta = self.x

        # --- 1. PREDICTION ---
        delta_x, delta_y, F02, F12 = self._arc_motion(v, theta, self.omega, dt)
        new_px = px + delta_x
        new_py = py + delta_y
        new_theta = theta + self.omega * dt
        if new_theta > np.pi:
            new_theta -= 2 * np.pi
        elif new_theta < -np.pi:
            new_theta += 2 * np.pi

        self.x[0] = new_px
        self.x[1] = new_py
        self.x[2] = v
        self.x[3] = new_theta

        # Fast sparse Jacobian for the position/heading motion model.
        F03, F13 = -delta_y, delta_x

        # Expand F P F.T for the sparse motion Jacobian without allocating matrices.
        p00, p01, p02, p03 = self.P[0, 0], self.P[0, 1], self.P[0, 2], self.P[0, 3]
        p11, p12, p13 = self.P[1, 1], self.P[1, 2], self.P[1, 3]
        p22, p23, p33 = self.P[2, 2], self.P[2, 3], self.P[3, 3]
        n00 = p00 + 2 * F02 * p02 + 2 * F03 * p03 + F02 * F02 * p22 + 2 * F02 * F03 * p23 + F03 * F03 * p33 + self.Q[0, 0]
        n01 = p01 + F12 * p02 + F13 * p03 + F02 * p12 + F03 * p13 + F02 * F12 * p22 + (F02 * F13 + F03 * F12) * p23 + F03 * F13 * p33
        n02 = p02 + F02 * p22 + F03 * p23
        n03 = p03 + F02 * p23 + F03 * p33
        n11 = p11 + 2 * F12 * p12 + 2 * F13 * p13 + F12 * F12 * p22 + 2 * F12 * F13 * p23 + F13 * F13 * p33 + self.Q[1, 1]
        n12 = p12 + F12 * p22 + F13 * p23
        n13 = p13 + F12 * p23 + F13 * p33
        n22 = p22 + self.Q[2, 2]
        n23 = p23
        n33 = p33 + heading_process_noise
        self.P[0, 0], self.P[0, 1], self.P[1, 0], self.P[0, 2], self.P[2, 0] = n00, n01, n01, n02, n02
        self.P[0, 3], self.P[3, 0], self.P[1, 1], self.P[1, 2], self.P[2, 1] = n03, n03, n11, n12, n12
        self.P[1, 3], self.P[3, 1], self.P[2, 2], self.P[2, 3], self.P[3, 2] = n13, n13, n22, n23, n23
        self.P[3, 3] = n33

        # --- 2. INNOVATION GATING ---
        y0 = z[0] - self.x[0]
        y1 = z[1] - self.x[1]
        if (y0*y0 + y1*y1) > 6.25:  # Squared threshold (2.5^2) to avoid slow np.linalg.norm square root
            consecutive = 1
            if self._last_rejected_measurement is not None:
                dx = z[0] - self._last_rejected_measurement[0]
                dy = z[1] - self._last_rejected_measurement[1]
                if dx * dx + dy * dy <= self.MAX_REACQUIRE_STEP ** 2:
                    consecutive = self._rejected_steps + 1
            self._rejected_steps = consecutive
            self._last_rejected_measurement = z.copy()
            if self._rejected_steps >= self.REACQUIRE_AFTER:
                self.x[0], self.x[1] = z[0], z[1]
                self.P.fill(0.0)
                self.P[0, 0] = self.P[1, 1] = max(
                    self.R_val, self.MIN_MEASUREMENT_VARIANCE
                )
                self.P[2, 2] = self.P[3, 3] = 0.25
                self._rejected_steps = 0
                self._last_rejected_measurement = None
                self.last_reacquired = True
            return self.x[:2].copy()

        self._rejected_steps = 0
        self._last_rejected_measurement = None
        observed_variance = 0.5 * (y0 * y0 + y1 * y1 - self.P[0, 0] - self.P[1, 1])
        if observed_variance < self.MIN_MEASUREMENT_VARIANCE:
            observed_variance = self.MIN_MEASUREMENT_VARIANCE
        elif observed_variance > self.MAX_MEASUREMENT_VARIANCE:
            observed_variance = self.MAX_MEASUREMENT_VARIANCE
        self.R_val += self.NOISE_ADAPTATION * (observed_variance - self.R_val)

        # --- 3. ULTRA-FAST ANALYTICAL 2x2 INVERSE (Direct Scalar Math) ---
        measurement_variance = self.R_val * measurement_noise_scale
        S00 = self.P[0, 0] + measurement_variance
        S01 = self.P[0, 1]
        S10 = self.P[1, 0]
        S11 = self.P[1, 1] + measurement_variance

        det = S00 * S11 - S01 * S10
        inv_det = 1.0 / det if abs(det) >= 1e-9 else 1.0 / 1e-9

        # Direct analytical inverse components
        S_inv00 =  S11 * inv_det
        S_inv01 = -S01 * inv_det
        S_inv10 = -S10 * inv_det
        S_inv11 =  S00 * inv_det

        # Direct scalar Kalman Gain computation (Avoiding np.empty allocations)
        # K = P[:, :2] @ S_inv
        K00 = self.P[0, 0] * S_inv00 + self.P[0, 1] * S_inv10
        K01 = self.P[0, 0] * S_inv01 + self.P[0, 1] * S_inv11
        K10 = self.P[1, 0] * S_inv00 + self.P[1, 1] * S_inv10
        K11 = self.P[1, 0] * S_inv01 + self.P[1, 1] * S_inv11
        K20 = self.P[2, 0] * S_inv00 + self.P[2, 1] * S_inv10
        K21 = self.P[2, 0] * S_inv01 + self.P[2, 1] * S_inv11
        K30 = self.P[3, 0] * S_inv00 + self.P[3, 1] * S_inv10
        K31 = self.P[3, 0] * S_inv01 + self.P[3, 1] * S_inv11

        # State update
        self.x[0] += K00 * y0 + K01 * y1
        self.x[1] += K10 * y0 + K11 * y1
        self.x[2] += K20 * y0 + K21 * y1
        heading_correction = K30 * y0 + K31 * y1
        self.x[3] += heading_correction
        observed_turn_rate = heading_correction / elapsed
        turn_confidence = self._turn_confidence()
        turn_rate_gain = self.TURN_RATE_ADAPTATION + (
            self.MAX_TURN_RATE_ADAPTATION - self.TURN_RATE_ADAPTATION
        ) * turn_confidence
        self.omega += turn_rate_gain * (observed_turn_rate - self.omega)
        if self.omega > self.MAX_TURN_RATE:
            self.omega = self.MAX_TURN_RATE
        elif self.omega < -self.MAX_TURN_RATE:
            self.omega = -self.MAX_TURN_RATE

        p00, p01, p02, p03 = self.P[0, 0], self.P[0, 1], self.P[0, 2], self.P[0, 3]
        p10, p11, p12, p13 = self.P[1, 0], self.P[1, 1], self.P[1, 2], self.P[1, 3]
        p22, p23, p33 = self.P[2, 2], self.P[2, 3], self.P[3, 3]
        n00 = p00 - K00 * p00 - K01 * p10
        n01 = p01 - K00 * p01 - K01 * p11
        n02 = p02 - K00 * p02 - K01 * p12
        n03 = p03 - K00 * p03 - K01 * p13
        n11 = p11 - K10 * p01 - K11 * p11
        n12 = p12 - K10 * p02 - K11 * p12
        n13 = p13 - K10 * p03 - K11 * p13
        n22 = p22 - K20 * p02 - K21 * p12
        n23 = p23 - K20 * p03 - K21 * p13
        n33 = p33 - K30 * p03 - K31 * p13
        self.P[0, 0], self.P[0, 1], self.P[1, 0], self.P[0, 2], self.P[2, 0] = n00, n01, n01, n02, n02
        self.P[0, 3], self.P[3, 0], self.P[1, 1], self.P[1, 2], self.P[2, 1] = n03, n03, n11, n12, n12
        self.P[1, 3], self.P[3, 1], self.P[2, 2], self.P[2, 3], self.P[3, 2] = n13, n13, n22, n23, n23
        self.P[3, 3] = n33

        if self.x[2] < 0.0:
            self.x[2] = -self.x[2]
            self.x[3] += np.pi
            self.P[2, :] *= -1.0
            self.P[:, 2] *= -1.0
        if self.x[3] > np.pi:
            self.x[3] -= 2 * np.pi
        elif self.x[3] < -np.pi:
            self.x[3] += 2 * np.pi

        return self.x[:2].copy()

