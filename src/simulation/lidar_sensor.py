import numpy as np


class LidarSensor:
    """
    Simple 2D LiDAR-like sensor model.
    Converts true positions into noisy polar measurements.
    """

    def __init__(
        self,
        range_std: float = 0.5,
        angle_std: float = 0.01,
        max_range: float = 120.0,
    ):

        self.range_std = range_std
        self.angle_std = angle_std
        self.max_range = max_range

    def sense(self, states, sensor_origin=np.array([0.0, 0.0])):
        """
        Convert true states into noisy LiDAR measurements.
        """

        measurements = []

        for state in states:

            pos = np.array(state["position"])

            dx = pos[0] - sensor_origin[0]
            dy = pos[1] - sensor_origin[1]

            distance = np.sqrt(dx**2 + dy**2)
            angle = np.arctan2(dy, dx)

            # ignore out of range
            if distance > self.max_range:
                continue

            # add noise
            noisy_distance = distance + np.random.normal(0, self.range_std)
            noisy_angle = angle + np.random.normal(0, self.angle_std)

            measurements.append(
                {
                    "id": state["id"],
                    "distance": noisy_distance,
                    "angle": noisy_angle,
                }
            )

        return measurements