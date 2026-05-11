from src.simulation.environment import SimulationEnvironment
from src.simulation.lidar_sensor import LidarSensor
from src.estimation.multi_target_tracker import MultiObjectTracker


# -----------------------------
# INIT SYSTEM COMPONENTS
# -----------------------------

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

tracker = MultiObjectTracker(dt=0.1)


# -----------------------------
# SIMULATION LOOP
# -----------------------------

for step in range(15):

    env.step()

    true_states = env.get_states()
    measurements = lidar.sense(true_states)
    estimates = tracker.update(measurements)

    print("\n" + "=" * 50)
    print(f"STEP {step}")

    print("\nTRUE STATES:")
    for s in true_states:
        print(f"ID {s['id']} -> {s['position']}")

    print("\nTRACKED ESTIMATES:")
    for e in estimates:
        print(f"ID {e['id']} -> ({e['x']:.2f}, {e['y']:.2f})")