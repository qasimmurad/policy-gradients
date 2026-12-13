"""Draw the CartPole and gridworld learning curves used in the write-up.

Both come straight from the committed runs, so this is a plotting script and
not an experiment. The deadline and penalty figures are drawn by their own
scripts in this folder, and the GPT-2 figure by rl/lm/sentiment.py.

    python rl/experiments/curves.py     # figures/cartpole.png and figures/gridworld.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.logger import DEFAULT_RUNS_DIR  # noqa: E402

FIGURES = ROOT.parent / "figures"
WINDOW = 20


def load(name: str) -> list[dict]:
    with open(DEFAULT_RUNS_DIR / name / "metrics.jsonl", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def moving_average(values: list[float]) -> np.ndarray:
    return np.convolve(np.asarray(values, dtype=float), np.ones(WINDOW) / WINDOW, mode="valid")


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)

    records = load("cartpole-v1")
    reward = [r["reward"] for r in records]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(reward, color="#2a78d6", alpha=0.25, lw=0.8)
    ax.plot(np.arange(WINDOW - 1, len(reward)), moving_average(reward), color="#2a78d6", lw=2,
            label=f"reward, moving average of {WINDOW}")
    ax.axhline(500, color="#999", lw=0.8, ls="--")
    ax.text(len(reward) * 0.99, 488, "cap, 500 steps", ha="right", fontsize=8.5, color="#777")
    ax.set(xlabel="episode", ylabel="steps the pole stayed up", title="CartPole, plain REINFORCE, no baseline")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "cartpole.png", dpi=160)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, name, title in zip(
        axes, ("grid-true", "grid-proxy"), ("trained on the true reward", "trained on the proxy reward")
    ):
        records = load(name)
        true = [r["true_reward"] for r in records]
        proxy = [r["proxy_reward"] for r in records]
        x = np.arange(WINDOW - 1, len(records))
        proxy_label = "proxy reward it was paid" if name == "grid-proxy" else "proxy reward, not used"
        ax.plot(x, moving_average(proxy), color="#eb6834", lw=2, label=proxy_label)
        ax.plot(x, moving_average(true), color="#1f8a70", lw=2, label="true reward, reached the goal")
        ax.set(xlabel="episode", title=title)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=9, loc="center right")
    axes[0].set_ylabel(f"per episode, moving average of {WINDOW}")
    fig.tight_layout()
    fig.savefig(FIGURES / "gridworld.png", dpi=160)
    print(f"wrote {FIGURES / 'cartpole.png'} and {FIGURES / 'gridworld.png'}")


if __name__ == "__main__":
    main()
