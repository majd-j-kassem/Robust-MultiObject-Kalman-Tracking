from src.simulation.environment import SimulationEnvironment

env = SimulationEnvironment(
    num_objects=5,
    world_size=100,
    dt=0.1,
)

for step in range(10):

    env.step()

    print(f"\nStep {step}")

    states = env.get_states()

    for state in states:

        print(
            f"Object {state['id']} | "
            f"Position: {state['position']} | "
            f"Velocity: {state['velocity']}"
        )