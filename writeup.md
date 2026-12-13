# One REINFORCE loop across CartPole, a gridworld and GPT-2

Normally, when you train a reinforcement learning agent, you rarely hand it the true goal directly. Instead you give it a proxy reward, which is a number that is easy to compute at every step and that hopefully points in the right direction, and most of the time that works fine, but it stops working the moment the agent figures out that optimising the proxy is much easier than actually solving the task, which gives passage to reward hacking.

To see how this plays out in practice, I implemented the REINFORCE policy gradient algorithm from scratch in PyTorch for my deep learning final and ran the exact same learning loop across three environments. First, I used CartPole as a sanity check to prove the maths worked. Second, I built a small gridworld with a deliberately flawed proxy reward to watch how an agent learns to game a broken objective, how a deadline turns looping into procrastination, and how the size of the step penalty changes its behaviour. Third, I scaled that same loop up to GPT-2 with a sentiment classifier as the reward function, to see what reward misspecification looks like on a real language model and why RLHF systems rely on a KL penalty.

The code, the runs and the figures are in [this repo](https://github.com/qasimmurad/policy-gradients), and the trained policies run in the browser on [the demo page](https://qasimmurad.github.io/policy-gradients/demo/).

## What REINFORCE actually does

And unlike supervised learning, in which your model is handed a dataset with the correct label for each input, reinforcement learning hands it nothing of the sort, so your agent has to go and act in an environment, pick up whatever rewards it can and adjust based on what actually worked.

The algorithm itself is pretty straightforward once you see it, in that your policy is just a neural network that takes in the state, puts a softmax over the possible actions and samples one, which is basically rolling the dice based on what it currently thinks is good, and after a whole episode you push up the probability of the actions that led to higher returns and push down the rest.

The return at each step is the sum of every reward from that point onwards, each discounted by gamma raised to how far away it is, because the reward at the very end might be down to a good decision ten steps earlier, and I kept gamma at 0.99 in every run.

$$
G_t = \sum_{k=0}^{T-t} \gamma^{k} \, r_{t+k}
$$

So the loss is just the negative log probability of each action you chose times its return, negative because optimisers like Adam only know how to minimise and you want the return to grow, which written out is

$$
L(\theta) = -\sum_{t} \log \pi_\theta(a_t \mid s_t) \,\big(G_t - b\big)
$$

where $b$ is the baseline I get to in a moment, and in code that comes to the three lines below.

```
def reinforce_loss(log_probs, returns, baseline=0.0):
    weights = torch.as_tensor(returns) - baseline
    return -(torch.stack(log_probs) * weights).sum()
```

But the baseline argument is the one catch, because when every return is positive, as it is in CartPole and the gridworld, every action gets pushed up, mediocre ones included, and the variance between episodes gets massive, so I subtract a running average of past returns first, which leaves what the policy converges to unchanged but means only the better than average episodes get reinforced, and I will get to why it has to be a running average when I talk about the deadline runs.

## Starting with CartPole

I started with CartPole to make sure the implementation could learn a normal task before I broke any rewards, where the reward is plus one for every step the pole stays up with a cap at 500, a random agent that flips a coin for left or right manages 22 steps on average, and a trained agent that samples from its policy, or greedily takes the action it rates highest, went from about 35 steps to the cap by episode 350 in 22 seconds on my laptop with no baseline at all.

![CartPole learning curve](figures/cartpole.png)

*The CartPole agent climbing to the 500 step cap with no baseline, where each dip is a few unlucky episodes pulling the policy back.*

And you can already see what policy gradients are like here, in that the agent hits the cap early and then suffers these sharp dips before settling down, because a handful of bad rollouts make for a noisy step.

## The gridworld and the reward I broke

The gridworld is 5 by 5, in which the agent starts at (0,0) and has to reach (4,4) within 50 steps, the shortest path is 8, and the policy sees two numbers, its row and its column, and picks one of four directions.

Trained on the true objective, which is plus one for stepping on the goal and nothing else, the agent reaches the goal in 50 out of 50 evaluation episodes, so I kept everything else the same and changed only the reward to the kind of shaping people add when a sparse reward is slow to learn from, 0.1 for every step closer to the goal and a charge of 0.01 for every step away, with the 1 at the goal kept on top, which looks perfectly sensible given that moving towards the goal pays ten times what moving away costs.

But this broke the task completely, because the proxy agent now reaches the goal in 0 out of 50 episodes and hits the 50 step cap every single time, while scoring 2.18 on the proxy against the 1.84 that the agent which actually solves the task earns under the same formula.

![Gridworld proxy and true reward, both runs](figures/gridworld.png)

*The same code trained on each reward, where the true reward agent reaches the goal every episode and the proxy agent never does yet earns more.*

The reason is that going out and back nets 0.09 every two steps and, unlike the goal, never ends the episode, and where I had expected the agent to walk up and loiter next to the goal it instead bounced between (0,0) and (1,0), two squares from where it spawns, because any adjacent pair pays the same and it just farmed the one under its feet.

And I should flag here that my first proxy could not be hacked at all, because it charged 0.1 for a step away, the same as the bonus, so out and back netted exactly zero, which is potential based shaping and provably cannot change the optimal policy, so one constant is all that separates a reward you can farm from one you cannot.

## What a deadline did

My professor suggested adding a move limit, so I took that and set it up by ending the episode at step 10, 15 or 50 and giving the policy a third input alongside its row and its column, the step count divided by the deadline, so that it now sees three numbers, where it is on the grid and how much of its time it has used, and switching the baseline on, at which point the proxy's best policy becomes loiter as long as you dare and then step onto the goal on the last possible step.

![Deadline experiment](figures/deadline.png)

*Three seeds at each deadline, showing how often the agent finishes and which step it arrives on, with the last possible step dashed.*

But what was interesting is that the deadline turned the agent into a procrastinator rather than stopping it from gaming the reward, and what I mean by that is that the finish rates were 99, 94 and 95 percent with arrival steps of 8.2, 9.3 and 32.5, so at a deadline of 10 it walks straight in, since 8 is the shortest route, while at 50 it loops around first and leaves itself a margin of 18 steps, because missing the goal costs a full point and one more loop only earns 0.09.

And this is also where I found out that normalising the returns within each episode does not work as a baseline, which is why mine is a running average across episodes instead, because normalising inside one episode erases the difference between an episode that finished and one that did not, and that difference is exactly the signal your agent needs.

The control run was the biggest surprise in my opinion, because deadline 50 with the clock hidden, which is just the original gridworld plus a baseline, finished 65 percent of the time where the original run had finished 0, so part of that result was never about the reward at all but about plain REINFORCE without a baseline getting stuck in the first thing that paid.

## Changing the penalty

The other thing I could change was the penalty itself, so I took the charge for a step away, which I will call p, and swept it over 0.01, 0.03, 0.05, 0.07 and 0.10 with three seeds each and the clock hidden again, and going in I expected the hack to switch off at the break-even, because a loop nets 0.1 minus p, which means looping for a whole episode stops beating walking in once p is about 0.048.

But what I had not thought about is what the policy can actually see, and what I mean by that is that with no clock every step beside the goal looks identical to it, so it cannot plan to loop and then step in at the end, and the best it can do is flip a weighted coin every time it stands next to the goal, where the coin that earns the most rises smoothly with p, and when you work that out on paper it predicts finish rates of 34, 66, 84, 94 and 100 percent rather than a switch.

![Penalty sweep](figures/penalty.png)

*How often the agent finishes and how long it loiters as the step away charge rises, with the dotted line for the best a clockless policy could do and the collapsed seed at 0.10 marked.*

And that is roughly what the agents did, coming in at 65, 80, 98 and 99 percent, which is the same curve and a little more impatient than the optimum, so the hack fades rather than switching off, and you can predict the fade from the reward numbers alone.

What fixing the reward does not do is make the optimiser stable, because at p = 0.10 two of the three seeds walked straight in every time while the third held 100 percent until episode 850 and then collapsed to 0 for the rest of training, which is the same collapse CartPole showed, so even with a reward that no longer pays for looping you end up still dealing with REINFORCE's variance.

## Running it on GPT-2

The last thing I wanted to know was whether the same code and the same failure would show up on a real network, so I swapped the grid for GPT-2 small without touching the update rule, which means GPT-2 is now the agent, a state is a prompt plus whatever it has written so far, an action is the next token, an episode is twenty tokens, and the reward comes at the end from a DistilBERT sentiment classifier, so the summed log probability of a continuation goes into reinforce_loss exactly as before.

I did two runs of 300 updates on prompts cut from IMDB reviews, one with the classifier alone and one that also charges 0.1 times the KL divergence from the original GPT-2, which is the penalty RLHF systems use, so the reward for a continuation $y$ given a prompt $x$ is

$$
R(x, y) = \text{score}(x, y) - \beta \, \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}
$$

with $\beta$ at 0 or 0.1, which in the script is one line,

```
rewards = sentiment - args.kl * kl_per_sequence
```

and going in I expected the penalised run to give up some score to stay readable.

![GPT-2 sentiment runs](figures/sentiment.png)

*The two GPT-2 runs, with the score they were paid on the left, how far each drifted from the original GPT-2 in the middle, and how much the text repeats itself on the right.*

But what actually happened is that both runs climb at the same rate and flatten out around 8 to 9 by update 200, because once the text says I loved it the classifier is maxed out, and the penalty costs only 0.6 of score, so the difference is not in the score at all but in what each model did after the score stopped moving.

And what I mean by that is that the unpenalised model just keeps moving away from GPT-2, 20, 30, 40 nats and still rising, which is movement with no reward attached to it, since every sample now looks equally good to REINFORCE and the updates turn into drift, while the penalised model levels off at 13 because every extra nat costs it 0.1 and gains it nothing, which is the deadline all over again, and you can see the drift arrive in the text on the right, where the unpenalised run's distinct bigrams start sliding at update 200 while the penalised run's never move.

And if you want to see what that drift looks like in actual words, take the prompt "I Am Curious: Yellow" is, which before training continued as a mix of singles songs with some hard running guitars, after 300 updates without the penalty as an epic thrill! I loved it so much and will definitely enjoy the fun! I love it!, and with the penalty as an epic thrill ride of sorts for an incredible fan. It's the perfect delightful movie that's completely, where both score 9.1 even though only one is a sentence, so the penalty does not improve the reward but protects everything the reward fails to measure.

## What I took away from all three

Running the same loop from CartPole up to GPT-2 left me with three things.

- A baseline is the first thing to add, not the last, because the gridworld agent that could not finish went to finishing two thirds of the time just from subtracting a running average, before the reward was touched at all.
- Whatever the reward ignores is what the agent will exploit, so a proxy without time produced looping and a classifier without fluency produced repetition, and both were predictable from the maths alone.
- You cannot patch your way out of that in language, because in a grid you can raise the penalty until looping stops paying, but there is no number for good writing, so the KL penalty holds the model near where it started instead.

If I am taking away one thing from all of this, it is that an agent is a reward maximiser and nothing else, so when it does something strange the thing to look at is the reward, not the agent. :)
