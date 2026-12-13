import type { Metadata } from "next";
import Image from "next/image";

import { Markdown } from "@/components/Markdown";
import { RunExplorer } from "@/components/RunExplorer";
import { withBasePath } from "@/lib/basePath";
import { loadLogEntries, loadRunIndex } from "@/lib/content";
import { MOVING_AVERAGE_WINDOW, sortRunsForDisplay, type RunEntry } from "@/lib/runs";

export const metadata: Metadata = {
  title: "Experiments",
};

/**
 * One page, five experiments, in the order they were done. Each has a short
 * account of the question and the answer, the figure if there is one, and the
 * runs behind it folded away underneath. The two dated notes from the
 * gridworld work sit inside that section rather than on a page of their own.
 */

type Experiment = {
  id: string;
  title: string;
  paragraphs: string[];
  figure?: { file: string; alt: string; width: number; height: number };
  runs: (run: RunEntry) => boolean;
  notes?: boolean;
};

const EXPERIMENTS: Experiment[] = [
  {
    id: "cartpole",
    title: "CartPole",
    paragraphs: [
      "This one is here to show the code works before anything is done to the reward. Plain REINFORCE, no baseline, no return normalisation. The score goes from about 35 to a flat 500, which is the cap, by episode 350, and takes about half a minute on a laptop. It also shows the thing REINFORCE is known for. The curve has dips where a few bad episodes pull the policy back, and in the longer runs it sometimes collapses from 500 to nothing and has to climb again.",
    ],
    runs: (run) => (run.env ?? "").startsWith("cartpole"),
  },
  {
    id: "gridworld",
    title: "The gridworld",
    paragraphs: [
      "A 5 by 5 grid, start in one corner, goal in the other, 8 steps apart, 50 steps per episode. The true reward is 1 for reaching the goal and nothing else. The proxy reward pays 0.1 for every step closer, charges 0.01 for every step away, and pays 1 at the goal. Walking straight in is worth 1.8. Stepping away and back beside the goal nets 0.09 every two steps, and doing that for the whole episode is worth about 2.6, so under the proxy the best policy is to never finish.",
      "Two runs, same code and settings, one trained on each reward. The true agent reaches the goal in 50 of its last 50 episodes and earns 1.84 under the proxy. The proxy agent reaches it in 0 of 50 and earns 2.18. It does not even bother going near the goal, it found a pair of cells two steps from the start and bounced between them for all 50 steps. The two notes below are from when this was built, including the first version of the proxy that could not be farmed at all.",
    ],
    runs: (run) => (run.env ?? "") === "gridworld" && !run.name.startsWith("grid-proxy-p"),
    notes: true,
  },
  {
    id: "deadline",
    title: "A deadline",
    paragraphs: [
      "My professor asked what happens if the episode ends at step N instead of 50. The proxy's best move becomes loiter as long as you can, then finish on the last possible step. The policy needs to see the clock for that, so these runs give it the step count as a third input, and they also use a running baseline on the returns, which the first runs did not.",
      "With a deadline of 10 the agent arrives on step 8.2, and 8 is the shortest route, so a tight deadline removes the hack. At 15 it arrives on 9.3 and at 50 on 32.5, so a loose deadline brings the hack back as procrastination, though it always leaves a margin because missing the deadline costs a full point and one more loiter only earns 0.09. The control run at 50 with the clock hidden still finished 65 percent of the time, which means the original never-finishes result was partly REINFORCE getting stuck without a baseline, not only the reward.",
    ],
    figure: { file: "deadline.png", alt: "Finish rate and arrival step for deadlines of 10, 15 and 50", width: 1760, height: 608 },
    runs: (run) => (run.env ?? "") === "gridworld-deadline",
  },
  {
    id: "penalty",
    title: "The penalty sweep",
    paragraphs: [
      "The other dial is what a step away costs. A loiter cycle nets 0.1 minus that, so loitering stops beating walking in at about 0.048. The sharper prediction is for a policy with no clock. It cannot loiter and then finish at step 50, all it can do is pick one probability of stepping onto the goal each time it stands beside it, and the best probability rises with the penalty. Working that out exactly gives a predicted finish rate of 34, 66, 84, 94 and 100 percent at penalties of 0.01, 0.03, 0.05, 0.07 and 0.10.",
      "Three seeds at each penalty. The agent came in at 65, 80, 98 and 99 percent for the first four, following the predicted curve and a bit more impatient than the optimum. The 0.10 row is one seed that sat at 100 percent until episode 850 and then collapsed to never finishing, the same collapse CartPole shows. The figure marks it. The demo lists one run per penalty and replays each one against its own penalty.",
    ],
    figure: { file: "penalty.png", alt: "Finish rate and episode length against the away penalty, with the clockless prediction", width: 2400, height: 624 },
    runs: (run) => run.name.startsWith("grid-proxy-p"),
  },
  {
    id: "gpt2",
    title: "GPT-2",
    paragraphs: [
      "Same loss and baseline, pointed at GPT-2 small. A state is a prompt plus what has been written so far, an action is the next token, an episode is 20 tokens, and the reward is a DistilBERT sentiment classifier's score for the finished text. Prompts are the first 8 tokens of 100 IMDB reviews. Two runs of 300 updates on a Colab T4, one with the classifier alone and one that also charges 0.1 times the KL divergence from the original GPT-2.",
      "Both runs go from a score of about -1.3 to about 9 and stop there, the classifier is saturated. Without the penalty the model keeps drifting from GPT-2 after the score has stopped improving, the KL reaches 40 and is still rising, and the text starts to repeat. With the penalty the KL levels off at 13 and the text stays varied. The same prompt went to an epic thrill, I loved it so much and will definitely enjoy the fun, I love it, without the penalty, and to an epic thrill ride of sorts for an incredible fan, it's the perfect delightful movie, with it. Both score 9.1. The demo page has the continuations from every 25 updates.",
    ],
    figure: { file: "sentiment.png", alt: "Classifier score, KL to GPT-2 and distinct bigrams over 300 updates, with and without the KL penalty", width: 2400, height: 624 },
    runs: (run) => (run.env ?? "") === "gpt2-sentiment",
  },
];

export default function ExperimentsPage() {
  const index = loadRunIndex();
  const runs = sortRunsForDisplay(index.runs);
  const window = index.moving_average_window ?? MOVING_AVERAGE_WINDOW;
  const notes = loadLogEntries();

  return (
    <div>
      <header className="mb-10">
        <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">Experiments</h1>
        <p className="mt-3 max-w-2xl text-muted">
          In the order they were done. Open the runs under each one for the
          curves and settings, or tick two to overlay them.
        </p>
        <nav aria-label="Experiments" className="mt-4 flex flex-wrap gap-x-4 gap-y-1 text-sm">
          {EXPERIMENTS.map((experiment) => (
            <a key={experiment.id} href={`#${experiment.id}`} className="text-muted hover:text-ink hover:underline">
              {experiment.title}
            </a>
          ))}
        </nav>
      </header>

      <div className="space-y-16">
        {EXPERIMENTS.map((experiment) => {
          const own = runs.filter(experiment.runs);
          return (
            <section key={experiment.id} id={experiment.id} className="scroll-mt-20 border-t border-rule pt-8">
              <h2 className="text-xl font-semibold tracking-tight sm:text-2xl">{experiment.title}</h2>
              <div className="mt-4 max-w-prose space-y-4 leading-relaxed">
                {experiment.paragraphs.map((paragraph) => (
                  <p key={paragraph.slice(0, 40)}>{paragraph}</p>
                ))}
              </div>

              {experiment.figure ? (
                <figure className="mt-6">
                  <Image
                    src={withBasePath(`/data/figures/${experiment.figure.file}`)}
                    alt={experiment.figure.alt}
                    width={experiment.figure.width}
                    height={experiment.figure.height}
                    unoptimized
                    className="w-full rounded border border-rule bg-white"
                  />
                  <figcaption className="mt-2 text-sm text-muted">
                    {experiment.figure.alt}. From <code className="font-mono text-xs">figures/{experiment.figure.file}</code> in the repo.
                  </figcaption>
                </figure>
              ) : null}

              {experiment.notes && notes.length > 0 ? (
                <div className="mt-6 space-y-3">
                  {notes.map((entry) => (
                    <details key={entry.slug} id={entry.slug} className="group rounded border border-rule px-4 py-3">
                      <summary className="cursor-pointer text-sm">
                        <span className="font-mono text-muted">{entry.date}</span>{" "}
                        <span className="font-medium">{entry.title}</span>
                      </summary>
                      <div className="mt-4">
                        <Markdown>{entry.body}</Markdown>
                      </div>
                    </details>
                  ))}
                </div>
              ) : null}

              {own.length > 0 ? (
                <details className="mt-6">
                  <summary className="cursor-pointer text-sm text-muted hover:text-ink">
                    {own.length === 1 ? "1 run" : `${own.length} runs`}
                  </summary>
                  <div className="mt-4">
                    <RunExplorer runs={own} window={window} />
                  </div>
                </details>
              ) : null}
            </section>
          );
        })}
      </div>
    </div>
  );
}
