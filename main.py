from matplotlib import pyplot as plt

from src.simulation.environment import SimulationEnvironment
from src.simulation.lidar_sensor import LidarSensor
from src.estimation.multi_target_tracker import MultiObjectTracker
from src.visualization.live_visualizer import LiveVisualizer
import matplotlib
matplotlib.use("TkAgg")
# -----------------------------
# INIT SYSTEM COMPONENTS
# -----------------------------

env = SimulationEnvironment(
    num_objects=5,
    world_size=100,
    dt=0.1,
)

lidar = LidarSensor(
    noise_std=0.8,
)

tracker = MultiObjectTracker(dt=0.1)
visualizer = LiveVisualizer(
    world_size=100
)

# -----------------------------
# SIMULATION LOOP
# -----------------------------

for step in range(100):

    env.step()

    true_states = env.get_states()
    measurements = lidar.measure(true_states)
    estimates = tracker.update(measurements)
    visualizer.update(
    true_states,
    measurements,
    estimates,
)

    print("\n" + "=" * 50)
    print(f"STEP {step}")

    print("\nTRUE STATES:")
    for s in true_states:
        print(f"ID {s['id']} -> {s['position']}")

    print("\nTRACKED ESTIMATES:")
    for e in estimates:
        print(f"ID {e['id']} -> ({e['x']:.2f}, {e['y']:.2f})")

#plt.ioff()
#plt.show()
input("Simulation finished. Press Enter to close...")