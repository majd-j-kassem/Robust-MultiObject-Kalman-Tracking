import matplotlib.pyplot as plt


class LiveVisualizer:
    """
    Real-time visualization for:
    - true states
    - measurements
    - kalman estimates
    """

    def __init__(self, world_size=100):

        self.world_size = world_size

        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(8, 8))

    def update(
        self,
        true_states,
        measurements,
        estimates,
    ):

        self.ax.clear()

        self.ax.set_xlim(0, self.world_size)
        self.ax.set_ylim(0, self.world_size)
        self.ax.set_title("Multi-Object Tracking")

        # TRUE STATES
        for state in true_states:
            x = state["position"][0]
            y = state["position"][1]

            self.ax.scatter(
                x,
                y,
                s=120,
                color="green",
                label="True Object",
            )

        # MEASUREMENTS
        for m in measurements:
            # الآن القياس موجود كمصفوفة x, y
            x = m["measurement"][0]
            y = m["measurement"][1]

            self.ax.scatter(
                x,
                y,
                marker="x",
                s=100,
                color="red",
                label="Lidar Measurement",
            )

        # ESTIMATES
        for est in estimates:
            self.ax.scatter(
                est["x"],
                est["y"],
                marker="s",
                s=80,
                color="blue",
                label="Kalman Estimate",
            )

        # تجنب تكرار التسميات في legend
        handles, labels = self.ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        self.ax.legend(by_label.values(), by_label.keys())

        plt.pause(0.01)