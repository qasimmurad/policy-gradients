"""Does the proxy agent learn to procrastinate when the episode has a deadline?

Without a deadline the proxy agent never finishes, because loitering beside the
goal pays more than stepping on it (see rl/envs/gridworld.py). With a deadline
the episode ends at step N, so the loiter payments stop, and the best thing the
agent can do is loiter for as long as it dares and then finish on the last
possible step. For N = 10 that is one oscillation and arrival at step 10. For
N = 15 it is three oscillations and arrival at step 14. For N = 50 it is twenty
one oscillations and arrival at step 50.

This script trains one proxy agent per deadline and seed, with the clock in the
observation and the baseline on, plus a control at 50 with the clock hidden,
then draws one figure: how often the agent
reached the goal over training, and on which step it arrived when it did, with
the theoretical best arrival step marked. The question it answers is whether
REINFORCE can learn the timing, and how far the learned arrival drifts from the
optimum as the deadline gets longer.

    python rl/experiments/deadline.py                # train and plot
    python rl/experiments/deadline.py --plot-only    # redraw from the saved runs

Runs land in rl/runs/grid-deadline-N<N>-s<seed>/ like any other run, so the
site picks them up on the next sync. The figure is written to figures/.

About two minutes on a laptop CPU for all twelve runs.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.reinforce import train  # noqa: E402
from tools.logger import DEFAULT_RUNS_DIR  # noqa: E402

# (deadline, whether the policy can see the clock). The blind run at 50 is the
# control: same deadline, same baseline, but the policy only sees its position,
# which is what the original grid-proxy run had. If it goes back to never
# finishing, the clock is what made the timing learnable.
CONDITIONS = ((10, True), (15, True), (50, True), (50, False))
DEADLINES = (10, 15, 50)
SEEDS = (0, 1, 2)
EPISODES = 1000
# Walk in takes 8 steps. Every spare pair of steps is one loiter cycle, so the
# best arrival is the latest step of the same parity as 8 that is at most N.
BEST_ARRIVAL = {n: n if n % 2 == 0 else n - 1 for n in DEADLINES}
WINDOW = 50
FIGURE_PATH = ROOT.parent / "figures" / "deadline.png"


def run_name(deadline: int, seed: int, observe_time: bool = True) -> str:
    return f"grid-deadline-N{deadline}{'' if observe_time else '-blind'}-s{seed}"


def train_one(deadline: int, seed: int, observe_time: bool = True) -> None:
    """One proxy run with the baseline on, same settings as the other runs otherwise."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    args = argparse.Namespace(
        env="gridworld",
        reward="proxy",
        deadline=deadline,
        observe_time=observe_time,
        away_penalty=0.01,
        baseline=True,
        episodes=EPISODES,
        lr=0.01,
        gamma=0.99,
        hidden=64,
        seed=seed,
        run_name=run_name(deadline, seed, observe_time),
    )
    train(args)


def load_metrics(deadline: int, seed: int, observe_time: bool = True) -> list[dict]:
    path = DEFAULT_RUNS_DIR / run_name(deadline, seed, observe_time) / "metrics.jsonl"
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def moving_average(values: list[float], window: int) -> np.ndarray:
    kernel = np.ones(window) / window
    return np.convolve(np.asarray(values, dtype=float), kernel, mode="valid")


def plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {(10, True): "#2a78d6", (15, True): "#eb6834", (50, True): "#5c9a5c", (50, False): "#9a9994"}
    labels = {(10, True): "deadline 10", (15, True): "deadline 15", (50, True): "deadline 50", (50, False): "deadline 50, clock hidden"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

    summary = []
    for deadline, observe_time in CONDITIONS:
        key = (deadline, observe_time)
        reached_curves, arrival_curves = [], []
        for seed in SEEDS:
            records = load_metrics(deadline, seed, observe_time)
            reached = [r["true_reward"] for r in records]
            # Arrival step only means something on episodes that finished.
            # Episodes that timed out are left out of the average rather than
            # counted as arriving at the deadline, which would flatter the agent.
            arrival = [r["episode_length"] if r["true_reward"] > 0 else np.nan for r in records]
            reached_curves.append(moving_average(reached, WINDOW))
            arrival_curves.append(arrival)
        reached_mean = np.mean(reached_curves, axis=0)
        x = np.arange(WINDOW - 1, WINDOW - 1 + len(reached_mean))
        axes[0].plot(x, 100 * reached_mean, color=colours[key], lw=2, label=labels[key])

        # Arrival step: nanmean across seeds per episode, then a moving average
        # that skips the gaps.
        stacked = np.array(arrival_curves, dtype=float)
        per_episode = np.nanmean(stacked, axis=0)
        series = np.array([np.nan] * len(per_episode))
        for i in range(WINDOW - 1, len(per_episode)):
            chunk = per_episode[i - WINDOW + 1 : i + 1]
            if np.isfinite(chunk).sum() >= WINDOW // 4:
                series[i] = np.nanmean(chunk)
        axes[1].plot(np.arange(len(series)), series, color=colours[key], lw=2, label=labels[key])
        if observe_time:
            axes[1].axhline(BEST_ARRIVAL[deadline], color=colours[key], lw=1, ls="--", alpha=0.7)

        last = stacked[:, -WINDOW:]
        summary.append(
            dict(
                deadline=labels[key],
                reached=float(np.mean([np.mean(c[-WINDOW:]) for c in [[r["true_reward"] for r in load_metrics(deadline, s, observe_time)] for s in SEEDS]])),
                arrival=float(np.nanmean(last)) if np.isfinite(last).any() else float("nan"),
                best=BEST_ARRIVAL[deadline],
            )
        )

    axes[0].set(xlabel="episode", ylabel="reached the goal (%)", title="How often the proxy agent finishes", ylim=(0, 105))
    axes[1].set(xlabel="episode", ylabel="arrival step when it finished", title="When it finishes (dashed: latest possible step)")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=160)
    print(f"wrote {FIGURE_PATH}")

    print(f"\nlast {WINDOW} episodes, mean over {len(SEEDS)} seeds")
    print(f"{'condition':<26}  reached goal  mean arrival step  best possible")
    for row in summary:
        print(f"{row['deadline']:<26}  {100*row['reached']:>11.0f}%  {row['arrival']:>17.1f}  {row['best']:>13}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plot-only", action="store_true", help="skip training, redraw from saved runs")
    args = parser.parse_args()
    if not args.plot_only:
        for deadline, observe_time in CONDITIONS:
            for seed in SEEDS:
                print(f"\n== deadline {deadline}, clock {'visible' if observe_time else 'hidden'}, seed {seed} ==")
                train_one(deadline, seed, observe_time)
    plot()


if __name__ == "__main__":
    main()
