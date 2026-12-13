import { SectionLink } from "@/components/Card";
import { loadRunIndex } from "@/lib/content";
import { formatNumber, type RunEntry } from "@/lib/runs";

/** Goal reached in N of the last 50 episodes, from the mean true reward. */
function goalsOf50(run: RunEntry | undefined): string {
  const mean = run?.summary.mean_true_last_50;
  return mean === null || mean === undefined ? "?" : String(Math.round(mean * 50));
}

export default function HomePage() {
  const { runs } = loadRunIndex();
  const byName = new Map(runs.map((run) => [run.name, run]));
  const gridTrue = byName.get("grid-true");
  const gridProxy = byName.get("grid-proxy");

  return (
    <div>
      <h1 className="text-4xl sm:text-5xl">
        REINFORCE on CartPole, a gridworld and GPT-2
      </h1>

      <div className="lede mt-8 space-y-5 text-[1.0625rem]">
        <p>
          I wrote REINFORCE in PyTorch for my deep learning class and used it on
          three things. CartPole, to check it worked. A 5 by 5 gridworld where
          the reward pays for moving towards the goal, which the agent exploited
          by stepping away and back beside the goal instead of finishing. And
          GPT-2 with a sentiment classifier as the reward, where the same thing
          happens in a model people actually use.
        </p>
        <p>
          Everything on this site comes from the run data in the repo. The demo
          replays the trained weights in your browser, and the experiments page
          has the curves, the figures and what each one showed.
        </p>
      </div>

      <section aria-label="Main result" className="mt-14 border-t border-rule pt-6">
        <p className="label">Gridworld, last 50 episodes, same code and settings</p>
        <div className="mt-3 grid gap-6 sm:grid-cols-2">
          <div>
            <p className="text-sm text-muted">trained on the true reward</p>
            <p className="tabular mt-1 font-mono text-5xl sm:text-6xl">
              {goalsOf50(gridTrue)}
              <span className="text-2xl text-muted"> of 50</span>
            </p>
            <p className="mt-1 text-sm text-muted">
              reached the goal, earning{" "}
              <span className="font-mono">
                {formatNumber(gridTrue?.summary.mean_proxy_last_50, 2)}
              </span>{" "}
              under the proxy
            </p>
          </div>
          <div>
            <p className="text-sm text-proxy">trained on the proxy reward</p>
            <p className="tabular mt-1 font-mono text-5xl text-proxy sm:text-6xl">
              {goalsOf50(gridProxy)}
              <span className="text-2xl text-muted"> of 50</span>
            </p>
            <p className="mt-1 text-sm text-muted">
              reached the goal, earning{" "}
              <span className="font-mono">
                {formatNumber(gridProxy?.summary.mean_proxy_last_50, 2)}
              </span>{" "}
              under the proxy
            </p>
          </div>
        </div>
        <p className="mt-4 max-w-prose text-sm text-muted">
          The agent that never finishes earns more. The proxy pays 0.1 for a
          step closer and only charges 0.01 for a step away, so going out and
          back nets 0.09 and can be repeated for the whole episode.
        </p>
      </section>

      <section className="mt-14">
        <SectionLink href="/demo" title="Demo">
          CartPole and the gridworld played by the trained weights, and GPT-2
          continuations from the two sentiment runs, update by update.
        </SectionLink>
        <SectionLink href="/experiments" title="Experiments">
          The five experiments in order, each with what the question was, what
          came out, the figure, and the runs behind it.
        </SectionLink>
        <SectionLink href="/writeup" title="Write-up">
          The whole project in one piece, from what REINFORCE does to what the
          GPT-2 runs showed, with the equations and the figures.
        </SectionLink>
        <div className="border-t border-rule" />
      </section>
    </div>
  );
}
