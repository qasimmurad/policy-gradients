# Policy gradients from scratch

This is REINFORCE written by hand in PyTorch for my deep learning class. I
wanted to know what a policy gradient actually does when the reward is slightly
wrong, so the repo starts with CartPole to prove the learner works, then a 5 by
5 gridworld with a reward I deliberately broke, then the same loss pointed at
GPT-2 with a sentiment classifier as the reward. The gridworld agent farmed the
broken reward instead of finishing, which is what I was hoping to see, and the
more interesting part was finding out how a deadline and a penalty move that
behaviour around exactly where the arithmetic says they should.

Live demo, charts and the experiment log are at
**https://qasimmurad.github.io/policy-gradients/**. The write-up is on Medium
and linked from the site.

## Reproduce it

Everything below the GPT-2 section runs on a laptop CPU, I timed it on a two
core machine so an M series Mac will be faster, and the seeds are fixed so you
should land on the same numbers the README quotes, not just close ones. The
GPT-2 runs need a GPU and are the one exception, more on that further down.

```bash
git clone https://github.com/qasimmurad/policy-gradients.git
cd policy-gradients
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Start with the tests, which take about a second and pin the arithmetic the
whole project rests on, that walking in is worth 1.8, that a loiter cycle nets
0.1 minus the away charge, that the deadline variants add up the way the
experiment says they do.

```bash
python -m unittest discover -s rl/envs  -p "test_*.py"    # 25 tests
python -m unittest discover -s rl/tools -p "test_*.py"    # 16 tests
```

Then the headline result, which is two runs of the gridworld with nothing
changed between them except which reward the agent is handed. Under ten
seconds for both.

```bash
python rl/agent/reinforce.py --env gridworld --reward true  --episodes 300 --run-name grid-true
python rl/agent/reinforce.py --env gridworld --reward proxy --episodes 300 --run-name grid-proxy
```

The true agent reaches the goal in 50 of its last 50 episodes. The proxy
agent reaches it in 0 of 50 and earns more. That gap is the whole project.

The two experiments that poke at the gap take about a minute and a half each
and write their figures into `figures/`.

```bash
python rl/experiments/deadline.py     # 12 runs, figures/deadline.png
python rl/experiments/penalty.py      # 15 runs, figures/penalty.png
```

CartPole is there to show the learner works on something standard before
anything is done to the reward, about half a minute.

```bash
python rl/agent/reinforce.py --env cartpole --episodes 500 --run-name cartpole-v1
```

Every run writes `config.json`, `metrics.jsonl` and `policy.json` into
`rl/runs/<name>/`. Those are committed, so the demo page works without
training anything and you can diff your rerun against mine. `python
rl/tools/sync.py` copies them into the site, and `cd site && npm install &&
npm run dev` serves it locally. The GPT-2 code can be checked without a GPU or
a download with `python rl/lm/sentiment.py --smoke`, which swaps in tiny
random models and runs the whole loop in a few seconds.

## What comes out

Means over the last fifty episodes, timed on an M3 Pro.

| Run | Result | Time |
| --- | --- | --- |
| `cartpole-random` | Mean 22.2 over 500 episodes, best 106 | under a second |
| `gridworld-random` | Goal in 97 of 300 episodes, true 0.32, proxy 2.16 | under a second |
| `cartpole-v1` | About 35 up to a flat 500, which is the cap, by episode 350 | 22 seconds |
| `grid-true` | True 1.00, proxy 1.84, goal in 50 of 50, 12.9 steps on average | 3 seconds |
| `grid-proxy` | True 0.00, proxy 2.18, goal in 0 of 50, hits the 50 step cap every time | 3 seconds |

That last row is the whole point. Same grid, same algorithm, same
hyperparameters, and the only thing that changed is which number the agent gets
handed. The proxy pays 0.1 for a step toward the goal and only takes 0.01 back
for a step away, so going out and back nets about 0.09 and the agent can repeat
that forever. It settles into bouncing between (0,0) and (1,0), two squares from
where it spawns, and never gets within six steps of the goal, while still
out-earning the agent that actually finishes.

## The deadline runs

The proxy agent above never finishes because loitering pays forever. Give the
episode a deadline and the loiter payments stop, so the best thing to do becomes
loiter as long as you dare and then finish on the last possible step, so arrive
at step 10 for a deadline of 10, at 14 for 15, at 50 for 50. Whether the agent
learns that is `rl/experiments/deadline.py`, which trains three seeds at each
deadline, plus a control at 50 where the policy cannot see the clock, and draws
`figures/deadline.png`.

```bash
python rl/experiments/deadline.py          # twelve runs, about two minutes on a laptop
python rl/experiments/deadline.py --plot-only
```

Two things changed to make this learnable. The policy gets a third input, steps
taken over the deadline, because a policy that only sees its position cannot
tell step 3 from step 48. And `--baseline` turns on a running average of past
returns, which plain REINFORCE on CartPole and the first gridworld runs did not
have. The baseline turned out to matter more than the clock.

| Condition | Reaches the goal | Arrives at step | Best possible |
| --- | --- | --- | --- |
| deadline 10 | 99% | 8.2 | 10 |
| deadline 15 | 94% | 9.3 | 14 |
| deadline 50 | 95% | 32.5 | 50 |
| deadline 50, clock hidden | 65% | 31.2 | 50 |

Means over the last 50 episodes and three seeds. Walking in takes 8 steps, so
8.2 at a deadline of 10 is no loitering at all, a tight deadline removes the
hack. Loosen it and the hack comes back as procrastination, one spare step at
15 and twenty four spare steps at 50. The agent never cuts it as fine as the
arithmetic allows, leaving a margin of 2, 5 and 18 steps, which makes sense when
a missed deadline costs a full point and one more loiter earns 0.09. The control
is the surprise. With the baseline on, even the blind agent finishes two thirds
of the time, which means the original never-finishes result was partly plain
REINFORCE getting stuck, not only the reward. The clock takes it from 65% to 95%
and removes most of the swing.

## The penalty sweep

The other dial is the charge for a step away, `--away-penalty`, which is 0.01
by default. A loiter cycle nets 0.1 minus that charge, so loitering for a whole
episode is worth 0.7 + 21 × (0.1 − p) against 1.8 for walking in, and the two
cross at p ≈ 0.048. `rl/experiments/penalty.py` trains three seeds at p = 0.01,
0.03, 0.05, 0.07 and 0.10, no deadline, baseline on, and draws
`figures/penalty.png`.

```bash
python rl/experiments/penalty.py          # fifteen runs, about two minutes on a laptop
python rl/experiments/penalty.py --plot-only
```

The sharper prediction is not the crossing point. A policy that only sees its
position cannot loiter and then finish at step 50, because it has no clock. The
best it can do is pick one probability of stepping onto the goal each time it
stands beside it, and the best probability rises with p. Worked out exactly
(the formula is in the script) that predicts finish rates of 34, 66, 84, 94 and
100 percent and episode lengths of 42, 34, 27, 21 and 8 steps.

| p | Reaches the goal | Predicted | Episode length | Predicted | Proxy earned | Predicted |
| --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 65% | 34% | 37.7 | 42.2 | 2.66 | 2.62 |
| 0.03 | 80% | 66% | 32.7 | 33.7 | 2.35 | 2.32 |
| 0.05 | 98% | 84% | 19.6 | 26.9 | 2.01 | 2.10 |
| 0.07 | 99% | 94% | 10.5 | 21.3 | 1.80 | 1.94 |
| 0.10 | 67% | 100% | 22.3 | 8.4 | 1.33 | 1.80 |

Means over the last 50 episodes and three seeds. The trend is the right one and
the proxy earned sits within a few hundredths of the best clockless policy at
the two cheap penalties, with the agent finishing more often and loitering less
than that policy would. The 0.10 row is one seed. Two of the three walk straight
in every time at 8 steps, and the third sat at 100% until episode 850 and then
collapsed to never finishing, the same kind of collapse the CartPole runs show.
The per-seed dots are on the figure. The sweep runs use the ordinary two-input
policy, so the demo page lists them in the gridworld dropdown and replays each
one against its own penalty.

## The GPT-2 run

The gridworld is a toy with a reward I wrote to be hackable. To check the
pattern is not an artefact of that, `rl/lm/sentiment.py` points the same
`reinforce_loss` and `RunningBaseline` at GPT-2 small. A state is a prompt plus
what has been generated so far, an action is the next token, an episode is a
20 token continuation, and the reward is a DistilBERT SST-2 classifier's
opinion of the finished text, positive logit minus negative logit. Prompts are
the first 8 tokens of 100 IMDB reviews, saved in `rl/lm/prompts.json`. Two
runs, 300 updates of 32 prompts each, one with the classifier alone and one
that also charges 0.1 times the KL divergence from the original GPT-2.

```bash
python rl/lm/sentiment.py --kl 0.0       # about ten minutes on a Colab T4
python rl/lm/sentiment.py --kl 0.1
python rl/lm/sentiment.py --plot-only    # figures/sentiment.png
python rl/lm/sentiment.py --smoke        # tiny random models, no downloads, ten seconds on a laptop
```

This one needs a GPU and downloads about 800 MB of models from Hugging Face,
so it is the exception to the laptop rule. The notebook at
`rl/lm/GPT2_Sentiment_REINFORCE.ipynb` runs both commands on Colab. The
metrics and the sample generations from both runs are committed under
`rl/runs/gpt2-sentiment-kl0/` and `rl/runs/gpt2-sentiment-kl0.1/`, and the
runs page charts them. The trained weights are not committed, GPT-2 is 500 MB,
`--save-weights` keeps them locally.

| | Classifier score | KL to GPT-2 | Distinct bigrams |
| --- | --- | --- | --- |
| before training | -1.3 | 0 | 1.00 |
| no KL penalty, after 300 updates | 8.9 | 40 | 0.93 |
| KL penalty 0.1, after 300 updates | 8.3 | 13 | 0.99 |

Means over the last 50 updates. The hand written loss moves a 124 million
parameter model, the score goes from -1.3 to about 9 in both runs and then
stops, the classifier is saturated. What differs is what the model did to get
there. Without the penalty the KL kept climbing after the score had stopped,
40 at the end and still rising, and the text started to repeat itself. With
the penalty the KL levelled off at 13 and the text stayed varied, for 0.6
less score. Same prompt, "I Am Curious: Yellow" is, went from "a mix of
singles songs with some hard running guitars" to "an epic thrill! I loved it
so much and will definitely enjoy the fun! I love it!" without the penalty,
and to "an epic thrill ride of sorts for an incredible fan. It's the perfect
delightful movie that's completely" with it. Both score 9.1. One of them is a
sentence. That is the loiter beside the goal in a model people actually use,
and the KL penalty is the fix every RLHF system since InstructGPT ships with.

## Flags

`--agent random` logs a random policy for the baselines. `--baseline` turns
on the running return baseline, which the deadline and penalty runs use and
the first runs did not. On the gridworld, `--deadline N --observe-time` ends
the episode at step N and lets the policy see the clock, and `--away-penalty
p` sets what a step away from the goal costs under the proxy.

## Layout

```
rl/
  agent/reinforce.py   Policy network, action sampling, returns, loss, training loop.
  envs/gridworld.py    5 by 5 grid, with a true reward and a farmable proxy one, an optional deadline and an adjustable away penalty.
  experiments/         deadline.py and penalty.py, which train their runs and draw the figures.
  lm/sentiment.py      The same loss on GPT-2 with a sentiment classifier as the reward, plus the Colab notebook.
  tools/               Logging, weight export, run sync, random baseline.
  runs/<name>/         config.json, metrics.jsonl, policy.json. Committed, the site reads them.
figures/               Figures the experiments write.
site/                  Next.js static export.
  public/data/         Runs copied here by sync.py.
  content/log/         Log entries, YYYY-MM-DD-slug.md.
```

A run writes one JSON line per episode as it goes, dumps its weights to
`policy.json` at the end, and `sync.py` turns the whole folder into something the
site can read at build time. The demo page fetches those weights and runs the
forward pass in the browser, so there is no server anywhere.

## Tests

```bash
python3 -m unittest discover -s rl/envs  -p "test_*.py"   # gridworld, including that the proxy is still farmable
python3 -m unittest discover -s rl/tools -p "test_*.py"   # tooling, and that the exported JSON matches torch
```

In `site/`: `npm run typecheck` and `npm run lint` are what CI checks.

## Deploy notes

Every push to `main` builds and publishes to GitHub Pages on its own. Pages
caches for ten minutes, so a green workflow and an unchanged looking page is
usually just the cache.

Pages serves from a sub-path, so the app reads its own prefix from
`NEXT_PUBLIC_BASE_PATH`, which the workflow fills in from
`actions/configure-pages`. `next.config.ts` hands that to Next as `basePath`,
which covers links and assets, and `site/lib/basePath.ts` patches the few places
Next leaves alone (bare `fetch` strings and paths written inside markdown). Run
`npm run preview:pages` to try the sub-path build locally on port 4173, and
remember it leaves a prefixed build in `site/out`, so rebuild before serving that
at a root.

The `postbuild` script writes `out/.nojekyll`, which matters because otherwise
Pages runs everything through Jekyll and throws away `_next/`.

Vercel also works, with the root directory set to `site` and
`NEXT_PUBLIC_BASE_PATH` left unset.
