"use client";

import { useState } from "react";

import { CartPoleDemo, type DemoRun as CartPoleRun } from "./CartPoleDemo";
import { GPT2Demo } from "./GPT2Demo";
import { GridWorldDemo, type DemoRun as GridWorldRun } from "./GridWorldDemo";

/**
 * Picks which environment the demo page is showing.
 *
 * Only one is mounted at a time, so the other one's animation loop is not
 * running in the background burning frames on something nobody is looking at.
 */
export function DemoSwitcher({
  cartpole,
  gridworld,
}: {
  cartpole: CartPoleRun[];
  gridworld: GridWorldRun[];
}) {
  const [environment, setEnvironment] = useState<"cartpole" | "gridworld" | "gpt2">("cartpole");

  return (
    <div>
      <div className="mb-8 flex gap-6 border-b border-rule">
        {(
          [
            ["cartpole", "CartPole"],
            ["gridworld", "Gridworld"],
            ["gpt2", "GPT-2"],
          ] as const
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            onClick={() => setEnvironment(key)}
            aria-current={environment === key ? "page" : undefined}
            className={[
              "-mb-px border-b-2 px-1 pb-3 text-sm transition-colors",
              environment === key
                ? "border-ink font-medium text-ink"
                : "border-transparent text-muted hover:text-ink",
            ].join(" ")}
          >
            {label}
          </button>
        ))}
      </div>

      {environment === "cartpole" ? (
        <>
          <p className="mb-8 max-w-2xl text-muted">
            Balance a pole on a moving cart. The physics are the Gymnasium
            equations rewritten in TypeScript, and the action comes from the
            trained network replayed from its exported weights.
          </p>
          <CartPoleDemo runs={cartpole} />
        </>
      ) : environment === "gpt2" ? (
        <>
          <p className="mb-8 max-w-2xl text-muted">
            GPT-2 is too big to replay here, so this shows what it wrote. Both
            sentiment runs saved a continuation for the same four prompts every
            25 updates. Drag through training and watch the one without a KL
            penalty drift into repeating itself while the other keeps writing
            sentences, for the same score.
          </p>
          <GPT2Demo />
        </>
      ) : (
        <>
          <p className="mb-8 max-w-2xl text-muted">
            Reach the bottom right corner. The agent is paid a proxy reward that
            gives +0.1 for a step towards the goal and takes only 0.01 back for a
            step away, so stepping off the goal and back pays +0.09 every two
            steps and never ends the episode. Watch the two counters separate.
          </p>
          <GridWorldDemo runs={gridworld} />
        </>
      )}
    </div>
  );
}
