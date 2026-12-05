"""Run Assignment 5 experiments with the course's simple_rl checkout."""

import argparse
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter


START = (1, 1)
GOAL = [(4, 4)]
WALL = [(1, 2)]
TRAP_WALLS = [(1, 2), (2, 1), (2, 2)]
DEFAULT_GAMMA = 0.95
DEFAULT_DELTA = 0.0001
MAX_ITERATIONS = 500

Q_CASES = {
    "epsilon-0.01": ["-ep", "0.01"],
    "epsilon-0.5": ["-ep", "0.5"],
    "epsilon-0.99": ["-ep", "0.99"],
    "epsilon-1": ["-ep", "1"],
    "epsilon-0": ["-ep", "0"],
    "alpha-0.01": ["-a", "0.01"],
    "alpha-0.5": ["-a", "0.5"],
    "alpha-0.99": ["-a", "0.99"],
    "uniform": ["-ex", "uniform"],
    "softmax": ["-ex", "softmax"],
    "annealing-off": ["-m", "learning"],
    "annealing-on": ["-m", "learning", "-an"],
    "trapped": [
        "-w", "4", "-H", "4", "-il", repr(START), "-gl", repr(GOAL),
        "-ll", "[]", "-W", repr(TRAP_WALLS),
    ],
}


def vi_cases():
    yield "1(a) layout", 4, 4, DEFAULT_GAMMA, DEFAULT_DELTA, GOAL, [(4, 3)], WALL
    for gamma in (0.9, 0.7, 0.1, 0.001, 1):
        yield "1(b) gamma", 4, 4, gamma, DEFAULT_DELTA, GOAL, [(4, 3)], WALL
    for delta in (1, 0.1, 0.01, 0.001, 0.0001):
        yield "1(c) delta", 4, 4, DEFAULT_GAMMA, delta, GOAL, [(4, 3)], WALL
    yield "1(d) trapped", 4, 4, DEFAULT_GAMMA, DEFAULT_DELTA, GOAL, [], TRAP_WALLS
    for size in (5, 10, 15, 20, 25):
        yield "1(e) timing", size, size, DEFAULT_GAMMA, DEFAULT_DELTA, [(3, 3)], [(3, 2)], [(2, 2)]


def run_vi(checkout, visualize):
    if visualize:
        try:
            import pygame
        except ModuleNotFoundError as error:
            if error.name != "pygame":
                raise
            raise SystemExit("The visualizer requires Pygame. Install pygame-ce in this environment.") from error

    sys.path.insert(0, str(checkout))
    from examples.value_iteration_update_viz_example import generate_MDP
    from simple_rl.planning.ValueIterationClass import ValueIteration

    print("case,width,height,grid_cells,modeled_states,gamma,delta,iterations,"
          "iteration_cap_reached,seconds,start_value,start_action", flush=True)
    for name, width, height, gamma, delta, goals, lava, walls in vi_cases():
        # Keep the sampled transition model fixed across parameter sweeps.
        random.seed(0)
        mdp = generate_MDP(width, height, START, goals, lava, gamma, walls, 0.05)
        started = perf_counter()
        vi = ValueIteration(mdp, max_iterations=MAX_ITERATIONS, delta=delta)
        iterations, _, policies, values = vi.run_vi_histories()
        elapsed = perf_counter() - started
        start = mdp.get_init_state()
        print(f"{name},{width},{height},{width * height},{len(vi.get_states())},"
              f"{gamma},{delta},{iterations},{iterations == MAX_ITERATIONS},"
              f"{elapsed:.6f},{values[-1][start]:.6f},{policies[-1][start]}",
              flush=True)
        if visualize and name in {"1(a) layout", "1(b) gamma", "1(d) trapped"}:
            # Closing a simple_rl window quits Pygame, so reinitialize for each grid.
            pygame.init()
            mdp.visualize_policy_values(policies[-1].__getitem__, values[-1].__getitem__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Path to the neevparikh/simple_rl checkout")
    subparsers = parser.add_subparsers(dest="experiment", required=True)
    vi = subparsers.add_parser("vi", help="Run the value iteration experiments")
    vi.add_argument("--visualize", action="store_true", help="Show final grids for 1(a), 1(b), and 1(d)")
    q = subparsers.add_parser("q", help="Run one Q-learning demo case")
    q.add_argument("case", choices=Q_CASES)
    q.add_argument("--output-dir", type=Path, default=Path("HW5/output"))
    args = parser.parse_args()

    checkout = args.checkout.resolve()
    if not (checkout / "examples" / "value_iteration_update_viz_example.py").is_file():
        parser.error(f"Course demo scripts were not found in {checkout}")

    # Reuse the workspace's writable Matplotlib cache when available.
    matplotlib_cache = Path(__file__).resolve().parents[1] / ".mplconfig"
    if matplotlib_cache.is_dir():
        os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))

    if args.experiment == "vi":
        run_vi(checkout, args.visualize)
        return

    demo = checkout / "examples" / "q_learning_viz_example.py"
    case_dir = (args.output_dir / args.case).resolve()
    case_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(checkout), env.get("PYTHONPATH")]))
    # The course fork uses the old macOS CPU timer, removed in Python 3.8.
    launcher = (
        "import runpy, sys, time\n"
        "time.clock = time.process_time\n"
        "sys.argv.pop(0)\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
    )
    subprocess.run(
        [sys.executable, "-c", launcher, str(demo), "-m", "agent", *Q_CASES[args.case]],
        cwd=case_dir,
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
