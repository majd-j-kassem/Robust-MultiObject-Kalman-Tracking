import numpy as np


class LidarSensor:
    """
    Simulated LiDAR sensor.
    Produces noisy position measurements.
    """

    def __init__(
        self,
        noise_std: float = 1.0,
    ):

        self.noise_std = noise_std

    def measure(
        self,
        object_states,
    ):
        """
        Generate noisy measurements.
        """

        measurements = []

        for state in object_states:

            true_position = state[
                "position"
            ]

            noise = np.random.normal(
                loc=0,
                scale=self.noise_std,
                size=2,
            )

            measured_position = (
                true_position + noise
            )

            measurements.append(
                {
                    "id": state["id"],
                    "measurement": measured_position,
                }
            )

        return measurements