# Potential Field Robot Navigation

Python simulations of local robot navigation using artificial potential fields. The robot moves towards a goal under an attractive force while nearby obstacles generate repulsive forces. Matplotlib visualizes the trajectory as the simulation progresses.

## Experiments

| Script | Description |
| --- | --- |
| `simple_movement.py` | Baseline potential field navigation |
| `variable_repulsion.py` | Distance-dependent repulsive force scaling |
| `force_normalization.py` | Force smoothing using a moving window |
| `dynamic_obstacles.py` | Moving-obstacle experiment |

## Setup

CI uses Python 3.11 on Linux. Run these commands from the repository root. Interactive examples require a graphical desktop.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

```bash
python simple_movement.py
python dynamic_obstacles.py
```

The scripts define the start, goal, obstacles, and force parameters in their main blocks. Adjust these values to explore how attraction, repulsion, influence radius, and step size affect the trajectory.

## Model parameters

- `k_att`: attraction gain towards the goal.
- `k_rep`: obstacle repulsion gain.
- `influence_radius`: distance beyond which an obstacle contributes no repulsion.
- `step_size`: displacement per iteration after normalizing the combined force.
- `max_steps`: iteration limit.
- `k_rep_scale`: exponent used to increase repulsion near obstacles in the variable and dynamic examples.
- `obstacle_speed`: displacement per iteration towards the robot in the dynamic example (not a calibrated physical velocity).

The dynamic example deliberately moves obstacles towards the robot, rather than following independent trajectories. The animation shows the path in green, the start in blue, the goal as a red star and obstacles as black squares.

## Limitations

The model represents a point robot in a 2D environment. Potential fields can get stuck in local minima or oscillate; this implementation does not guarantee a collision-free or globally optimal path. In the dynamic example, obstacle motion is a simplified rule, not a measured physical process.

## Verification

Run `python -m unittest discover -v` from the repository root. The GitHub Actions workflow also generates a demonstration under `outputs/` and attaches it to the run.

Run `python demo.py` for three baseline scenarios. Each panel reports the termination condition from the simulation.
