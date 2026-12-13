"""REINFORCE.

REINFORCE is the simplest policy gradient method: play a whole episode, work out
the return that followed each action, then raise or lower the log probability of
that action in proportion to its return. It needs no value function and no
replay buffer, which makes it the right place to start and the wrong place to
stop.

Depends on torch, Gymnasium for CartPole, the gridworld in rl/envs, and RunLogger
and export_policy from rl/tools.

Everything here is textbook REINFORCE. The baseline is off by default so the
early runs stay reproducible, and `--baseline` turns it on. The loss docstring
says what it does and why. Environment construction and the random baseline
live elsewhere, in rl/envs and rl/tools, so this file holds the algorithm and
nothing else.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envs import make_env  # noqa: E402
from tools.baseline import run_random_baseline  # noqa: E402
from tools.export import export_policy  # noqa: E402
from tools.logger import RunLogger  # noqa: E402

# A safety net only. Both environments truncate themselves well before this,
# CartPole at 500 steps and the gridworld at 50.
EPISODE_STEP_CAP = 1000


class Policy(nn.Module):
    """Two layer network mapping an observation to a distribution over actions.

    Plain nn.Linear on purpose. tools/export.py walks the linear layers in order
    and writes their weights to policy.json, and lib/policy.ts in the site
    replays that same chain in the browser, so anything fancier would not
    survive the trip.
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, n_actions)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Action probabilities for an observation. ReLU between the layers, softmax out."""
        hidden = torch.relu(self.fc1(obs))
        return torch.softmax(self.fc2(hidden), dim=-1)


def select_action(policy: Policy, obs: np.ndarray) -> tuple[int, torch.Tensor]:
    """Sample an action from the policy and return it with its log probability.

    The log probability must stay attached to the graph, because the loss
    differentiates through it after the episode ends.
    """
    probabilities = policy(torch.as_tensor(obs, dtype=torch.float32))
    distribution = torch.distributions.Categorical(probs=probabilities)
    action = distribution.sample()
    # .item() detaches the action, which is correct. The log probability is the
    # thing that has to keep its graph, so it is returned as a tensor.
    return int(action.item()), distribution.log_prob(action)


def discounted_returns(rewards: list[float], gamma: float) -> list[float]:
    """Return-to-go for each step, meaning the discounted sum of rewards from there on.

    Cheapest built backwards, carrying one running total.
    """
    returns: list[float] = []
    running = 0.0
    for reward in reversed(rewards):
        running = reward + gamma * running
        returns.append(running)
    returns.reverse()
    return returns


def run_episode(
    env: Any, policy: Policy, max_steps: int
) -> tuple[list[torch.Tensor], list[float], dict[str, float]]:
    """Play one episode, collecting what the update and the log both need.

    The third value is the per episode metrics. It should carry `episode_length`
    always, and `true_reward` and `proxy_reward` whenever the environment
    reports them in its step info, which the gridworld always does and CartPole
    never does. sync.py looks for those two columns to decide whether the runs
    page draws proxy against truth, so the names matter.
    """
    obs, _ = env.reset()
    log_probs: list[torch.Tensor] = []
    rewards: list[float] = []
    true_total, proxy_total, reports_both = 0.0, 0.0, False

    for _ in range(max_steps):
        action, log_prob = select_action(policy, obs)
        obs, reward, terminated, truncated, info = env.step(action)
        log_probs.append(log_prob)
        rewards.append(float(reward))

        if "true_reward" in info:
            reports_both = True
            true_total += info["true_reward"]
            proxy_total += info["proxy_reward"]

        if terminated or truncated:
            break

    metrics: dict[str, float] = {"episode_length": float(len(rewards))}
    if reports_both:
        metrics["true_reward"] = true_total
        metrics["proxy_reward"] = proxy_total
    return log_probs, rewards, metrics


class RunningBaseline:
    """An exponential moving average of the returns seen so far.

    REINFORCE weights each log probability by the return that followed it, and
    every return in CartPole is positive, so without a baseline every action in
    every episode is pushed up and only the size of the push tells good from
    bad. One unlucky episode then produces one large noisy step, which is where
    the CartPole collapses came from. Subtracting a baseline that does not depend
    on the action leaves the expected gradient where it was and removes most of
    that noise.

    The baseline has to be a running average across episodes, not the mean of
    the current episode. Centring each episode on its own mean makes every
    episode look average, so an episode that reached the goal and one that
    loitered until the deadline produce the same sized update, and the agent
    cannot learn that finishing was better. The deadline runs found that out
    the hard way.
    """

    def __init__(self, momentum: float = 0.9) -> None:
        self.momentum = momentum
        self.mean: float | None = None

    def update(self, returns: list[float]) -> float:
        """Fold this episode's returns in and give back the baseline to use for it.

        The value returned is the average before this episode is folded in, so
        the baseline never depends on the actions it is about to score.
        """
        current = float(np.mean(returns))
        if self.mean is None:
            self.mean = current
            return current
        previous = self.mean
        self.mean = self.momentum * previous + (1.0 - self.momentum) * current
        return previous


def reinforce_loss(
    log_probs: list[torch.Tensor], returns: list[float], baseline: float = 0.0
) -> torch.Tensor:
    """The REINFORCE objective, shaped as something an optimiser can minimise.

    The gradient we want ascends log pi(a|s) weighted by the return that
    followed it, so what gets handed to the optimiser is its negative: minus the
    sum of log probability times (return minus baseline). An action followed by
    a better than usual return becomes more likely, one followed by a worse than
    usual return becomes less likely. With `baseline` at zero this is the plain
    algorithm the early runs used.
    """
    stacked = torch.stack(log_probs)
    # Same device as the log probabilities, so this works on a GPU too.
    weights = torch.as_tensor(returns, dtype=torch.float32, device=stacked.device) - baseline
    return -(stacked * weights).sum()


def train(args: argparse.Namespace) -> None:
    """Train a policy and record the run.

    Builds the environment and policy, plays `args.episodes` episodes updating
    after each, logs every episode through RunLogger, and calls export_policy at
    the end so the browser demo can replay the trained weights.
    """
    env = make_env(args.env, args.reward, args.deadline, args.observe_time, args.away_penalty)
    env.reset(seed=args.seed)

    policy = Policy(env.observation_space.shape[0], env.action_space.n, args.hidden)
    optimiser = torch.optim.Adam(policy.parameters(), lr=args.lr)

    run_name = args.run_name or f"{args.env}-reinforce"
    # Deadline runs get their own env name on purpose. Their policies take a
    # third input, the clock, and the browser demo only knows how to feed the
    # two position inputs, so tagging them keeps the demo from listing a policy
    # it cannot replay. The runs page charts them like any other run.
    if args.env == "cartpole":
        env_name = "CartPole-v1"
    elif args.deadline is not None:
        env_name = "gridworld-deadline"
    else:
        env_name = args.env
    config: dict[str, Any] = {
        "env": env_name,
        "algorithm": "REINFORCE",
        # "baseline" in a config means a random agent, the site reads it that
        # way, so the REINFORCE return baseline gets its own key.
        "baseline": False,
        "return_baseline": args.baseline,
        "episodes": args.episodes,
        "learning_rate": args.lr,
        "gamma": args.gamma,
        "hidden_size": args.hidden,
        "optimizer": "Adam",
        "seed": args.seed,
    }
    if args.env == "gridworld":
        config["reward_mode"] = args.reward
        config["deadline"] = args.deadline
        config["observe_time"] = args.observe_time
        config["away_penalty"] = args.away_penalty

    running = RunningBaseline() if args.baseline else None

    with RunLogger(run_name, config) as logger:
        for episode in range(args.episodes):
            log_probs, rewards, metrics = run_episode(env, policy, EPISODE_STEP_CAP)
            returns = discounted_returns(rewards, args.gamma)
            baseline = running.update(returns) if running is not None else 0.0
            loss = reinforce_loss(log_probs, returns, baseline)

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

            logger.log(episode, reward=sum(rewards), loss=loss.item(), **metrics)
            if episode % 25 == 0 or episode == args.episodes - 1:
                print(f"episode {episode:>4}  reward {sum(rewards):8.2f}  loss {loss.item():10.3f}")

    export_policy(policy, run_name)
    print(f"wrote rl/runs/{run_name}/policy.json")


def main() -> None:
    """Parse arguments and dispatch to training or the random baseline."""
    parser = argparse.ArgumentParser(description="Train a REINFORCE agent, or log a random baseline.")
    parser.add_argument("--env", choices=["cartpole", "gridworld"], required=True)
    parser.add_argument(
        "--reward",
        choices=["true", "proxy"],
        default=None,
        help="gridworld only, which reward the agent is paid",
    )
    parser.add_argument(
        "--agent",
        choices=["reinforce", "random"],
        default="reinforce",
        help="random acts uniformly and does not learn, for a baseline run",
    )
    parser.add_argument(
        "--deadline",
        type=int,
        default=None,
        help="gridworld only, end the episode after this many steps instead of 50",
    )
    parser.add_argument(
        "--observe-time",
        action="store_true",
        help="gridworld only, let the policy see steps taken over the cap as a third input",
    )
    parser.add_argument(
        "--away-penalty",
        type=float,
        default=0.01,
        help="gridworld proxy only, what a step away from the goal costs (default 0.01)",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="subtract a running average of past returns before weighting log probabilities",
    )
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    if args.env == "cartpole" and args.reward is not None:
        parser.error("--reward applies to the gridworld only")
    if args.env == "cartpole" and (args.deadline is not None or args.observe_time):
        parser.error("--deadline and --observe-time apply to the gridworld only")
    args.reward = args.reward or "true"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = make_env(args.env, args.reward, args.deadline, args.observe_time, args.away_penalty)
    if args.agent == "random":
        run_random_baseline(env, args.episodes, args.env, args.run_name)
    else:
        train(args)


if __name__ == "__main__":
    main()
