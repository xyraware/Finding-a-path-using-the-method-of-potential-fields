"""Plot deterministic trajectories from the baseline potential-field model."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from simple_movement import PotentialFieldRobot


def main():
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, (title, obstacles) in zip(axes, [("Open field", []), ("Offset obstacle", [(1, 0.3)]), ("Force balance", [(1, 0)])]):
        robot = PotentialFieldRobot(3, 3, (0, 0), (1, 0), obstacles, k_rep=2, influence_radius=2, max_steps=100)
        status = "iteration limit"
        for _ in range(robot.max_steps):
            outcome = robot.step()
            if outcome != "moved":
                status = outcome
                break
        path = np.asarray(robot.path)
        ax.plot(*path.T, ".-", label="Trajectory")
        if obstacles:
            ax.scatter(*np.asarray(obstacles).T, marker="x", color="black", label="Obstacle")
        ax.scatter(*robot.goal, marker="*", color="orange", label="Goal")
        ax.set(title=f"{title}\n{status}", xlabel="x (model units)", xlim=(-0.4, 1.5), ylim=(-1.1, 0.8), aspect="equal")
        ax.legend(fontsize=8)
        print(title, status, robot.current_pos)
    axes[0].set_ylabel("y (model units)")
    fig.tight_layout()
    Path("outputs").mkdir(exist_ok=True)
    fig.savefig("outputs/trajectories.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
