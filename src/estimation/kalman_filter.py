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

    def initialize(self, x0: float, y0: float):
        """
        Initialize the filter with the first measurement.
        """
        self.x[0] = x0
        self.x[1] = y0
        self.x[2] = 0.0  # initial vx
        self.x[3] = 0.0  # initial vy
        self.P = np.eye(4)

    def predict(self):
        """
        Predict the next state.
        """
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, measurement):
        """
        Update state with a new measurement.
        """
        z = np.array(measurement)

        y = z - self.H @ self.x          # innovation
        S = self.H @ self.P @ self.H.T + self.R  # innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S) # Kalman gain

        I = np.eye(len(self.x))
        self.P = (I - K @ self.H) @ self.P
        self.x = self.x + K @ y

        return self.x