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

Use Python 3 and a virtual environment:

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

## Limitations

The model represents a point robot in a 2D environment. Potential fields can get stuck in local minima or oscillate; this implementation does not guarantee a collision-free or globally optimal path. In the dynamic example, obstacle motion is a simplified rule, not a measured physical process.
