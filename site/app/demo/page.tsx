import type { Metadata } from "next";

import { DemoSwitcher } from "@/components/DemoSwitcher";
import { loadRunIndex } from "@/lib/content";
import { pickDemoRun, type RunEntry } from "@/lib/runs";

export const metadata: Metadata = {
  title: "Demo",
};

/** Runs that can actually be replayed, best first, filtered to one environment. */
function playable(runs: RunEntry[], matches: (run: RunEntry) => boolean): RunEntry[] {
  const withPolicy = runs.filter((run) => run.has_policy && matches(run));
  const preferred = pickDemoRun(withPolicy);
  return [
    ...withPolicy.filter((run) => run.name === preferred?.name),
    ...withPolicy.filter((run) => run.name !== preferred?.name),
  ];
}

/**
 * The penalty sweep trained three seeds at each away penalty and all fifteen
 * exported weights, which is right for the result and wrong for a dropdown.
 * Keep one per penalty, the median seed by finish rate, so nobody is looking at
 * the luckiest or unluckiest run, and order the list so it reads as a story:
 * the original proxy run, then the sweep from cheap to expensive, then
 * everything else. The other seeds stay on the runs page.
 */
function demoGridworldRuns(runs: RunEntry[]): RunEntry[] {
  const sweep = new Map<number, RunEntry[]>();
  const rest: RunEntry[] = [];
  for (const run of runs) {
    const penalty = run.away_penalty;
    if (run.name.startsWith("grid-proxy-p") && typeof penalty === "number") {
      sweep.set(penalty, [...(sweep.get(penalty) ?? []), run]);
    } else {
      rest.push(run);
    }
  }
  const medians = [...sweep.entries()]
    .sort(([a], [b]) => a - b)
    .map(([, seeds]) => {
      const ranked = [...seeds].sort(
        (a, b) => (a.summary.mean_true_last_50 ?? 0) - (b.summary.mean_true_last_50 ?? 0),
      );
      return ranked[Math.floor(ranked.length / 2)];
    });
  const original = rest.filter((run) => run.name === "grid-proxy");
  const others = rest.filter((run) => run.name !== "grid-proxy");
  return [...original, ...medians, ...others];
}

export default function DemoPage() {
  const { runs } = loadRunIndex();

  const cartpole = playable(runs, (run) =>
    (run.env ?? "").toLowerCase().startsWith("cartpole"),
  ).map((run) => ({ name: run.name, baseline: run.baseline }));

  const gridworld = demoGridworldRuns(playable(runs, (run) => (run.env ?? "") === "gridworld")).map(
    (run) => ({
      name: run.name,
      baseline: run.baseline,
      rewardMode: run.reward_mode,
      awayPenalty: typeof run.away_penalty === "number" ? run.away_penalty : null,
    }),
  );

  return (
    <div>
      <header className="mb-8">
        <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">Demo</h1>
        <p className="mt-3 max-w-2xl text-muted">
          CartPole and the gridworld run in your browser, replaying the weights
          that came out of training. GPT-2 is too big for that, so its tab shows
          the text it wrote as training went on. Nothing is computed on a server.
        </p>
      </header>

      <DemoSwitcher cartpole={cartpole} gridworld={gridworld} />

      <section className="mt-12 border-t border-rule pt-8">
        <h2 className="text-sm font-medium">What you are looking at</h2>
        <p className="mt-2 max-w-2xl text-sm leading-relaxed text-muted">
          CartPole gives the agent four numbers, the position and velocity of
          the cart and the angle and angular velocity of the pole, and it pushes
          left or right. The gridworld gives it two, its row and column, and it
          moves one square. In both cases the same exported network is doing the
          deciding, through the same forward pass in lib/policy.ts.
        </p>
      </section>
    </div>
  );
}
