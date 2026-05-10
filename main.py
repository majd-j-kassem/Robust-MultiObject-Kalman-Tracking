from src.simulation.environment import SimulationEnvironment
from src.simulation.lidar_sensor import LidarSensor


env = SimulationEnvironment(
    num_objects=5,
    world_size=100,
    dt=0.1,
)

lidar = LidarSensor(
    range_std=0.8,
    angle_std=0.02,
    max_range=150.0,
)


for step in range(10):

    env.step()

    states = env.get_states()
    measurements = lidar.sense(states)

    print(f"\nStep {step}")

    print("TRUE STATES:")
    for s in states:
        print(f"  ID {s['id']} -> {s['position']}")

    print("\nLIDAR MEASUREMENTS:")
    for m in measurements:
        print(f"  ID {m['id']} -> r={m['distance']:.2f}, θ={m['angle']:.2f}")