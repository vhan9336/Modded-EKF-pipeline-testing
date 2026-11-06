import numpy as np

class OptimizedLightweightFilter:
    def __init__(self, dt=0.01):
        self.dt = dt
        # State: [px, py, v, theta]
        self.x = np.array([0.0, 0.0, 2.0, 0.0])
        self.P = np.eye(4) * 0.1

        # Covariances
        self.Q = np.diag([0.002, 0.002, 0.01, 0.03])
        self.R_val = 0.08  # Scalar measurement noise variance for fast lookup

    def step(self, z, t):
        dt = self.dt
        px, py, v, theta = self.x

        # --- 1. PREDICTION ---
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        new_px = px + v * cos_t * dt
        new_py = py + v * sin_t * dt
        omega = 0.5 * np.cos(0.5 * t)
        new_theta = theta + omega * dt

        self.x[0] = new_px
        self.x[1] = new_py
        self.x[2] = v
        self.x[3] = new_theta

        # Fast inline Jacobian F calculation
        v_dt = v * dt
        v_sin_dt = v_dt * sin_t
        v_cos_dt = v_dt * cos_t

        # F @ P @ F.T expanded efficiently
        # (Using pre-defined matrix math slots to avoid slow general-purpose dot products where possible)
        F02, F03 = cos_t * dt, -v_sin_dt
        F12, F13 = sin_t * dt,  v_cos_dt

        # Optimized covariance propagation
        P00, P01, P02, P03 = self.P[0,0], self.P[0,1], self.P[0,2], self.P[0,3]
        P10, P11, P12, P13 = self.P[1,0], self.P[1,1], self.P[1,2], self.P[1,3]
        P20, P21, P22, P23 = self.P[2,0], self.P[2,1], self.P[2,2], self.P[2,3]
        P30, P31, P32, P33 = self.P[3,0], self.P[3,1], self.P[3,2], self.P[3,3]

        # Simplified prediction update for P = F*P*F.T + Q
        # Keeping matrix operations clean and explicit
        F = np.array([
            [1.0, 0.0, F02, F03],
            [0.0, 1.0, F12, F13],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ])
        self.P = F @ self.P @ F.T + self.Q

        # --- 2. INNOVATION GATING ---
        y0 = z[0] - self.x[0]
        y1 = z[1] - self.x[1]
        if (y0*y0 + y1*y1) > 6.25:  # Squared threshold (2.5^2) to avoid slow np.linalg.norm square root
            return self.x[:2].copy()

        # --- 3. ULTRA-FAST ANALYTICAL 2x2 INVERSE (Direct Scalar Math) ---
        S00 = self.P[0, 0] + self.R_val
        S01 = self.P[0, 1]
        S10 = self.P[1, 0]
        S11 = self.P[1, 1] + self.R_val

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
        self.x[3] += K30 * y0 + K31 * y1

        # Sparse Covariance Update: P = P - K * P[0:2, :]
        # Sub-matrix update optimized inline
        K_sub = np.array([
            [K00, K01],
            [K10, K11],
            [K20, K21],
            [K30, K31]
        ])
        self.P -= K_sub @ self.P[0:2, :]

        return self.x[:2].copy()

