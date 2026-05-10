import numpy as np


class DynamicObject:
    """
    Represents a moving object in 2D space.
    Supports:
    - Constant velocity motion
    - Sudden acceleration changes
    - Random maneuvering
    """

    def __init__(
        self,
        object_id: int,
        initial_position: np.ndarray,
        initial_velocity: np.ndarray,
    ):

        self.object_id = object_id

        self.position = np.array(initial_position, dtype=float)
        self.velocity = np.array(initial_velocity, dtype=float)

        self.history = [self.position.copy()]

    def update(self, dt: float):
        """
        Update object motion.
        """

        # Random maneuver probability
        if np.random.rand() < 0.05:

            acceleration = np.random.uniform(-3, 3, size=2)

            self.velocity += acceleration * dt

        # Limit maximum velocity
        speed = np.linalg.norm(self.velocity)

        max_speed = 15.0

        if speed > max_speed:
            self.velocity = (self.velocity / speed) * max_speed

        # Position update
        self.position += self.velocity * dt

        # Save trajectory history
        self.history.append(self.position.copy())

    def get_state(self):
        """
        Return current object state.
        """

        return {
            "id": self.object_id,
            "position": self.position.copy(),
            "velocity": self.velocity.copy(),
        }