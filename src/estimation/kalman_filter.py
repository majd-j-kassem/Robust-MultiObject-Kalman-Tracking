import numpy as np


class KalmanFilter2D:
    """
    Constant velocity Kalman Filter for 2D tracking.
    State: [x, y, vx, vy]
    """

    def __init__(self, dt=0.1):

        self.dt = dt

        # State transition matrix
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1,  0],
            [0, 0, 0,  1],
        ])

        # Measurement matrix (we observe x, y only)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ])

        # Process noise
        self.Q = np.eye(4) * 0.1

        # Measurement noise
        self.R = np.eye(2) * 2.0

        self.P = np.eye(4)

        self.x = None  # state

    def initialize(self, x, y):

        self.x = np.array([x, y, 0.0, 0.0])

    def predict(self):

        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        return self.x

    def update(self, z):

        z = np.array(z)

        y = z - self.H @ self.x

        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y

        identity_matrix = np.eye(len(self.x))
        self.P = (identity_matrix - K @ self.H) @ self.P

        return self.x