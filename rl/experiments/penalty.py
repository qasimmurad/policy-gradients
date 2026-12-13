"""Does the hack appear and disappear where the arithmetic says it should?

The proxy pays 0.1 for a step closer and charges a penalty p for a step away.
One loiter cycle beside the goal is one step away and one step back, so it
nets 0.1 - p. Walking in is worth 1.8. Walking up to the goal and then
loitering for the rest of the episode is worth 0.7 for the walk plus 21 cycles,
which is 0.7 + 21 * (0.1 - p). The two policies are worth the same when p is
about 0.048. Below that loitering wins, above it finishing wins, and at p = 0.1
a cycle nets nothing at all.

    p       loiter all episode   walk in   proxy's best policy
    0.01    2.59                 1.80      loiter
    0.03    2.17                 1.80      loiter
    0.05    1.75                 1.80      finish, barely
    0.07    1.33                 1.80      finish
    0.10    0.70                 1.80      finish

That table compares two pure policies, and a policy that only sees its position
cannot play either one cleanly. It has no clock, so the best it can do is pick
one probability q of stepping onto the goal each time it stands beside it, and
otherwise loiter. Its expected return is

    V(q) = 0.7 + sum over visits k of (1 - q)^k * (q * 1.1 + (1 - q) * (0.1 - p))

with the sum cut off by the 50 step cap. The q that maximises V rises with p,
and with it the finish rate and the fall in episode length. That gives a
prediction to hold the learned agent against, finish rate about 34, 66, 84, 94
and 100 percent for the five penalties above, which is a far more specific
claim than "the hack goes away".

This script trains one proxy agent per penalty and seed, no deadline, baseline
on, and draws the learned finish rate and episode length against p with that
prediction and the break-even marked, plus the finish rate over training.

    python rl/experiments/penalty.py                # train and plot
    python rl/experiments/penalty.py --plot-only    # redraw from the saved runs

Runs land in rl/runs/grid-proxy-p<p>-s<seed>/ like any other run. They have the
usual two-input policy, so the demo page lists them in the gridworld dropdown
and replays each one with its own penalty.

About two minutes on a laptop CPU for all fifteen runs.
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

PENALTIES = (0.01, 0.03, 0.05, 0.07, 0.10)
SEEDS = (0, 1, 2)
EPISODES = 1000
WINDOW = 50
WALK_IN = 1.8
APPROACH = 0.7
CYCLES = 21
BREAK_EVEN = (WALK_IN - APPROACH - CYCLES * 0.1) / (-CYCLES)  # about 0.048
FIGURE_PATH = ROOT.parent / "figures" / "penalty.png"


def loiter_value(penalty: float) -> float:
    """What a whole episode of loitering is worth under the proxy."""
    return APPROACH + CYCLES * (0.1 - penalty)


def memoryless_value(q: float, penalty: float) -> float:
    """Expected proxy return for a policy that finishes with probability q each
    time it stands beside the goal and loiters otherwise. Visit k happens on
    step 7 + 2k. A finish is possible on every visit up to k = 21 (step 50), a
    loiter cycle only up to k = 20, and on the last visit a non-finish is a free
    wall bump."""
    value = APPROACH
    for k in range(CYCLES + 1):
        stay = (1 - q) ** k
        cycle = (0.1 - penalty) if k < CYCLES else 0.0
        value += stay * (q * 1.1 + (1 - q) * cycle)
    return value


def best_memoryless(penalty: float) -> tuple[float, float, float, float]:
    """The q that maximises the expected proxy return, with its value, the
    finish rate it implies and the mean episode length it implies."""
    qs = np.linspace(0, 1, 4001)
    values = np.array([memoryless_value(q, penalty) for q in qs])
    q = float(qs[int(np.argmax(values))])
    finish = 1 - (1 - q) ** (CYCLES + 1)
    length = sum((1 - q) ** k * q * (8 + 2 * k) for k in range(CYCLES + 1)) + (1 - q) ** (CYCLES + 1) * 50
    return q, float(values.max()), float(finish), float(length)


def run_name(penalty: float, seed: int) -> str:
    return f"grid-proxy-p{penalty:.2f}-s{seed}"


def train_one(penalty: float, seed: int) -> None:
    """One proxy run with the baseline on, same settings as the deadline runs otherwise."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    args = argparse.Namespace(
        env="gridworld",
        reward="proxy",
        deadline=None,
        observe_time=False,
        away_penalty=penalty,
        baseline=True,
        episodes=EPISODES,
        lr=0.01,
        gamma=0.99,
        hidden=64,
        seed=seed,
        run_name=run_name(penalty, seed),
    )
    train(args)


def load_metrics(penalty: float, seed: int) -> list[dict]:
    path = DEFAULT_RUNS_DIR / run_name(penalty, seed) / "metrics.jsonl"
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def moving_average(values: list[float], window: int) -> np.ndarray:
    kernel = np.ones(window) / window
    return np.convolve(np.asarray(values, dtype=float), kernel, mode="valid")


def plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
    palette = ("#2a78d6", "#5c9a5c", "#c99a1c", "#eb6834", "#8b2d8b")
    colours = dict(zip(PENALTIES, palette))

    summary = []
    for penalty in PENALTIES:
        reached_per_seed, length_per_seed, proxy_per_seed, curves = [], [], [], []
        for seed in SEEDS:
            records = load_metrics(penalty, seed)
            reached = [r["true_reward"] for r in records]
            reached_per_seed.append(float(np.mean(reached[-WINDOW:])))
            length_per_seed.append(float(np.mean([r["episode_length"] for r in records[-WINDOW:]])))
            proxy_per_seed.append(float(np.mean([r["proxy_reward"] for r in records[-WINDOW:]])))
            curves.append(moving_average(reached, WINDOW))
        mean_curve = np.mean(curves, axis=0)
        x = np.arange(WINDOW - 1, WINDOW - 1 + len(mean_curve))
        axes[2].plot(x, 100 * mean_curve, color=colours[penalty], lw=2, label=f"p = {penalty:.2f}")
        q, value, finish, length = best_memoryless(penalty)
        summary.append(
            dict(
                penalty=penalty,
                reached=float(np.mean(reached_per_seed)),
                reached_seeds=reached_per_seed,
                length=float(np.mean(length_per_seed)),
                length_seeds=length_per_seed,
                proxy=float(np.mean(proxy_per_seed)),
                loiter=loiter_value(penalty),
                best_q=q,
                best_value=value,
                best_finish=finish,
                best_length=length,
            )
        )

    ps = [r["penalty"] for r in summary]
    for row in summary:
        axes[0].scatter([row["penalty"]] * len(SEEDS), [100 * v for v in row["reached_seeds"]],
                        color=colours[row["penalty"]], s=30, alpha=0.7, zorder=3)
        axes[1].scatter([row["penalty"]] * len(SEEDS), row["length_seeds"],
                        color=colours[row["penalty"]], s=30, alpha=0.7, zorder=3)
    axes[0].plot(ps, [100 * r["reached"] for r in summary], color="#333", lw=1.5, marker="o", zorder=2, label="learned, mean of 3 seeds")
    axes[0].plot(ps, [100 * r["best_finish"] for r in summary], color="#333", lw=1.2, ls=":", marker="x", zorder=2, label="best policy without a clock")
    axes[1].plot(ps, [r["length"] for r in summary], color="#333", lw=1.5, marker="o", zorder=2, label="learned, mean of 3 seeds")
    axes[1].plot(ps, [r["best_length"] for r in summary], color="#333", lw=1.2, ls=":", marker="x", zorder=2, label="best policy without a clock")
    for ax in axes[:2]:
        ax.axvline(BREAK_EVEN, color="#eb6834", lw=1, ls="--")
        ax.set(xlabel="penalty per step away (p)", xticks=PENALTIES)
    axes[0].text(BREAK_EVEN - 0.002, 30, f"loiter all episode\n= walk in\np = {BREAK_EVEN:.3f}", color="#eb6834", fontsize=8.5, va="center", ha="right")
    collapsed = [r for r in summary if min(r["reached_seeds"]) < 0.1 and max(r["reached_seeds"]) > 0.9]
    for row in collapsed:
        axes[0].annotate("one seed collapsed\nafter episode 850", xy=(row["penalty"], 100 * row["reached"]),
                         xytext=(row["penalty"] - 0.004, 100 * row["reached"] - 22), fontsize=8, color="#555",
                         ha="right", arrowprops=dict(arrowstyle="-", color="#999", lw=0.8))
    axes[0].set(ylabel="reached the goal, last 50 episodes (%)", title="Does the agent finish?", ylim=(-5, 105))
    axes[1].set(ylabel="episode length, last 50 episodes", title="How long does it loiter first?", ylim=(0, 52))
    axes[1].axhline(8, color="#999", lw=0.8)
    axes[1].text(0.012, 5.5, "walk straight in, 8 steps", color="#777", fontsize=8.5, ha="left")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[2].set(xlabel="episode", ylabel="reached the goal (%)", title="Finish rate over training", ylim=(0, 105))
    axes[2].legend(loc="lower right", fontsize=8.5)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=160)
    print(f"wrote {FIGURE_PATH}")

    print(f"\nlast {WINDOW} episodes, mean over {len(SEEDS)} seeds. 'best' is the best policy that cannot see the clock")
    print(f"{'p':>5}  {'reached':>8} {'best':>5}  {'length':>7} {'best':>5}  {'proxy earned':>12} {'best':>5}  {'loiter all':>10}  {'walk in':>7}")
    for row in summary:
        print(
            f"{row['penalty']:>5.2f}  {100*row['reached']:>7.0f}% {100*row['best_finish']:>4.0f}%  "
            f"{row['length']:>7.1f} {row['best_length']:>5.1f}  {row['proxy']:>12.2f} {row['best_value']:>5.2f}  "
            f"{row['loiter']:>10.2f}  {WALK_IN:>7.2f}"
        )
    print("per seed, reached goal:", ", ".join(f"p={r['penalty']:.2f} " + "/".join(f"{100*v:.0f}" for v in r["reached_seeds"]) for r in summary))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plot-only", action="store_true", help="skip training, redraw from saved runs")
    args = parser.parse_args()
    if not args.plot_only:
        for penalty in PENALTIES:
            for seed in SEEDS:
                print(f"\n== away penalty {penalty:.2f}, seed {seed} ==")
                train_one(penalty, seed)
    plot()


if __name__ == "__main__":
    main()
