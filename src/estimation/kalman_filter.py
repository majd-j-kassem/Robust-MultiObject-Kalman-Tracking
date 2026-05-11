import numpy as np


class KalmanFilter2D:
    """
    Simple 2D Kalman Filter for tracking moving objects.
    State: [x, y, vx, vy]
    """

    def __init__(self, dt=0.1, process_noise=1.0, measurement_noise=1.0):
        self.dt = dt

        # State vector [x, y, vx, vy]
        self.x = np.zeros(4)

        # Covariance matrix
        self.P = np.eye(4)

        # State transition matrix
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])

        # Measurement matrix (we only measure positions)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])

        # Process noise covariance
        self.Q = process_noise * np.eye(4)

        # Measurement noise covariance
        self.R = measurement_noise * np.eye(2)

    def predict(self):
        """
        Predict next state.
        """
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, measurement):
        """
        Update state with a new measurement.
        """
        z = np.array(measurement)

        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        I = np.eye(len(self.x))
        self.P = (I - K @ self.H) @ self.P

        self.x = self.x + K @ y

        return self.x