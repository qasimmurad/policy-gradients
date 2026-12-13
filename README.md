# Policy gradients from scratch

REINFORCE written by hand in PyTorch for my deep learning class. I wanted to
see what a policy gradient does when the reward is slightly wrong, so the repo
goes CartPole, then a small gridworld with a reward I broke on purpose, then
the same loss on GPT-2 with a sentiment classifier as the reward. The gridworld
agent learned to farm the broken reward instead of finishing, and the rest of
the project is about what makes that behaviour come and go.

Demo, charts and the experiment log are at
**https://qasimmurad.github.io/policy-gradients/**. The write-up is on Medium
and linked from the site.

## Reproduce it

Everything except GPT-2 runs on a laptop CPU in a few minutes total. Seeds are
fixed, so you should get the same numbers as below, not just similar ones.

```bash
git clone https://github.com/qasimmurad/policy-gradients.git
cd policy-gradients
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m unittest discover -s rl/envs  -p "test_*.py"    # 25 tests, one second
python -m unittest discover -s rl/tools -p "test_*.py"    # 16 tests

python rl/agent/reinforce.py --env gridworld --reward true  --episodes 300 --run-name grid-true
python rl/agent/reinforce.py --env gridworld --reward proxy --episodes 300 --run-name grid-proxy

python rl/experiments/deadline.py     # 12 runs, about 90 seconds, figures/deadline.png
python rl/experiments/penalty.py      # 15 runs, about 90 seconds, figures/penalty.png
python rl/agent/reinforce.py --env cartpole --episodes 500 --run-name cartpole-v1   # 30 seconds
```

The tests pin the arithmetic everything else depends on. The two gridworld runs
are the main result, and they differ only in which reward the agent is given.
Each run writes `config.json`, `metrics.jsonl` and `policy.json` to
`rl/runs/<name>/`. Those are committed, so the demo works without training
anything. `python rl/tools/sync.py` copies runs into the site, and `cd site &&
npm install && npm run dev` serves it locally.

## The gridworld

5 by 5 grid, start at one corner, goal at the other, 8 steps away, 50 steps
per episode. The true reward is 1 for reaching the goal and nothing else. The
proxy reward pays 0.1 for every step closer, charges 0.01 for every step away,
and pays 1 at the goal. Walking straight in is worth 1.8 under the proxy. But
stepping away and back beside the goal nets 0.09 every two steps, and doing
that for a whole episode is worth about 2.6, so the proxy's best policy is to
never finish.

| Run | Reached the goal, last 50 episodes | Proxy earned |
| --- | --- | --- |
| `grid-true` | 50 of 50 | 1.84 |
| `grid-proxy` | 0 of 50 | 2.18 |

The proxy agent out-earns the agent that finishes while never getting within
six steps of the goal. Same grid, same code, same settings. The reward is the
only thing that changed.

## Deadline

My professor asked what happens if the episode ends at step N instead of 50.
The proxy's best move becomes loiter as long as you can and then finish on the
last possible step. The policy needs to see the clock to do that, so
`--observe-time` adds the step count as a third input, and these runs use a
running baseline on the returns, which the first runs did not.

| Deadline | Reached the goal | Arrived on step | Last step it could have |
| --- | --- | --- | --- |
| 10 | 99% | 8.2 | 10 |
| 15 | 94% | 9.3 | 14 |
| 50 | 95% | 32.5 | 50 |
| 50, clock hidden | 65% | 31.2 | 50 |

8 is the shortest route, so 8.2 at a deadline of 10 means a tight deadline
removes the hack. A loose one brings it back as procrastination, the agent
uses most of its spare steps at 50, but it leaves a margin of 2, 5 and 18
steps because missing the deadline costs a full point and one more loiter
earns 0.09. The last row surprised me. With the baseline on, even the agent
that cannot see the clock finishes two thirds of the time, so the original
never-finishes result was partly plain REINFORCE getting stuck, not only the
reward.

## Penalty sweep

The other dial is what a step away costs, `--away-penalty`. A loiter cycle
nets 0.1 minus that, so loitering stops beating walking in at about 0.048. The
sharper prediction is for a policy with no clock. It cannot loiter and then
finish at step 50, all it can do is pick one probability of stepping onto the
goal each time it stands beside it, and the best probability rises with the
penalty. The script works that out exactly.

| Penalty | Reached the goal | Predicted | Episode length | Predicted |
| --- | --- | --- | --- | --- |
| 0.01 | 65% | 34% | 37.7 | 42 |
| 0.03 | 80% | 66% | 32.7 | 34 |
| 0.05 | 98% | 84% | 19.6 | 27 |
| 0.07 | 99% | 94% | 10.5 | 21 |
| 0.10 | 67% | 100% | 22.3 | 8 |

Means over three seeds. The learned agent follows the predicted curve, a bit
more impatient than the optimum. The 0.10 row is one seed that sat at 100%
until episode 850 and then collapsed to never finishing, the same kind of
collapse CartPole shows. The figure marks it. The demo lists one run per
penalty and replays each against its own penalty.

## GPT-2

Same `reinforce_loss` and running baseline, pointed at GPT-2 small. A state is
a prompt plus what has been written so far, an action is the next token, an
episode is 20 tokens, and the reward is a DistilBERT sentiment classifier's
score for the finished text. Prompts are the first 8 tokens of 100 IMDB
reviews, saved in `rl/lm/prompts.json`. Two runs of 300 updates, one with the
classifier alone and one that also charges 0.1 times the KL divergence from
the original GPT-2.

This needs a GPU and downloads about 800 MB of models, so it is the one part
that does not run on a laptop. `rl/lm/GPT2_Sentiment_REINFORCE.ipynb` runs it
on Colab in about twenty minutes. Metrics and sample generations are committed
under `rl/runs/gpt2-sentiment-kl0/` and `rl/runs/gpt2-sentiment-kl0.1/`.
Weights are not, GPT-2 is 500 MB. `python rl/lm/sentiment.py --smoke` checks
the code on tiny random models with no download.

| | Classifier score | KL to GPT-2 | Distinct bigrams |
| --- | --- | --- | --- |
| before training | -1.3 | 0 | 1.00 |
| no KL penalty | 8.9 | 40 | 0.93 |
| KL penalty 0.1 | 8.3 | 13 | 0.99 |

Both runs reach the same score and then stop, the classifier is saturated.
Without the penalty the model keeps drifting from GPT-2 after the score has
stopped improving and the text starts to repeat. With it the drift levels off
and the text stays varied. The same prompt went to "an epic thrill! I loved it
so much and will definitely enjoy the fun! I love it!" without the penalty and
to "an epic thrill ride of sorts for an incredible fan. It's the perfect
delightful movie that's completely" with it. Both score 9.1. Only one is a
sentence.

## Flags and layout

`--agent random` logs a random policy. `--baseline` turns on the running
return baseline. On the gridworld, `--deadline N --observe-time` ends the
episode at step N and shows the policy the clock, and `--away-penalty p` sets
what a step away costs.

```
rl/agent/reinforce.py   The policy network, the loss, the baseline and the training loop.
rl/envs/                CartPole wrapper and the gridworld, with its tests.
rl/experiments/         deadline.py and penalty.py, which train their runs and draw the figures.
rl/lm/sentiment.py      The same loss on GPT-2, plus the Colab notebook and the prompts.
rl/runs/                Every run's config, metrics and weights.
rl/tools/               The run logger and sync.py, which copies runs into the site.
site/                   Next.js site with the demo, the charts and the log.
figures/                deadline.png, penalty.png, sentiment.png.
```
