import numpy as np

class StandardEKF:
    """A heavier baseline filter simulating full matrix operations and inversions."""

    def __init__(self, dt=0.01):
        self.dt = dt
        self.x = np.zeros(4)
        self.P = np.eye(4) * 1.0
        self.Q = np.eye(4) * 0.01
        self.R = np.eye(2) * 0.5

        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])

    def step(self, z):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        y = z - (self.H @ self.x)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

        return self.x[:2].copy()