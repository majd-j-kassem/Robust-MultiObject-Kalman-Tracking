import numpy as np

from src.simulation.dynamic_objects import (
    DynamicObject,
)


class SimulationEnvironment:
    """
    Multi-object simulation environment.
    """

    def __init__(
        self,
        num_objects: int = 5,
        world_size: float = 100.0,
        dt: float = 0.1,
    ):

        self.num_objects = num_objects

        self.world_size = world_size

        self.dt = dt

        self.objects: list[
            DynamicObject
        ] = []

        self._initialize_objects()

    def _initialize_objects(self):
        """
        Create random objects.
        """

        for i in range(
            self.num_objects
        ):

            initial_position = (
                np.random.uniform(
                    low=0,
                    high=self.world_size,
                    size=2,
                )
            )

            initial_velocity = (
                np.random.uniform(
                    low=-5,
                    high=5,
                    size=2,
                )
            )

            obj = DynamicObject(
                object_id=i,
                initial_position=initial_position,
                initial_velocity=initial_velocity,
            )

            self.objects.append(obj)

    def step(self):
        """
        Advance simulation.
        """

        for obj in self.objects:

            obj.update(self.dt)

            self._handle_boundaries(
                obj
            )

    def _handle_boundaries(
        self,
        obj,
    ):
        """
        Bounce objects on boundaries.
        """

        for dim in range(2):

            if obj.position[dim] <= 0:

                obj.position[dim] = 0

                obj.velocity[dim] *= -1

            elif (
                obj.position[dim]
                >= self.world_size
            ):

                obj.position[dim] = (
                    self.world_size
                )

                obj.velocity[dim] *= -1

    def get_states(self):
        """
        Return all object states.
        """

        return [
            obj.get_state()
            for obj in self.objects
        ]