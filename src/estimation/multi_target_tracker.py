import numpy as np
from src.estimation.kalman_filter import KalmanFilter2D


class MultiObjectTracker:
    """
    Manages multiple Kalman Filters + data association.
    """

    def __init__(self, dt=0.1, max_objects=10):

        self.dt = dt
        self.filters = {}
        self.max_objects = max_objects

    def _get_or_create_filter(self, obj_id, measurement):

        if obj_id not in self.filters:

            kf = KalmanFilter2D(self.dt)
            kf.initialize(measurement[0], measurement[1])

            self.filters[obj_id] = kf

        return self.filters[obj_id]

    def update(self, measurements):

        estimates = []

        for m in measurements:

            obj_id = m["id"]

            # convert polar → cartesian
            x = m["distance"] * np.cos(m["angle"])
            y = m["distance"] * np.sin(m["angle"])

            kf = self._get_or_create_filter(obj_id, (x, y))

            kf.predict()
            state = kf.update([x, y])

            estimates.append(
                {
                    "id": obj_id,
                    "x": state[0],
                    "y": state[1],
                }
            )

        return estimates