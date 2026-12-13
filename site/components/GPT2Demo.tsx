"use client";

import { useEffect, useMemo, useState } from "react";

import { runDataUrl } from "@/lib/runs";

/**
 * The GPT-2 part of the demo page.
 *
 * GPT-2 cannot be replayed in a browser the way the gridworld policy can, it
 * is 124 million parameters, so this shows what it wrote instead. Both
 * sentiment runs saved a continuation for the same four prompts every 25
 * updates, with the classifier's score. Pick a prompt, drag the slider, and
 * read what each run was producing at that point in training.
 */

type Sample = { prompt: string; response: string; sentiment: number };
type Samples = Record<string, Sample[]>;

const RUNS = [
  { name: "gpt2-sentiment-kl0", label: "no KL penalty", tone: "text-proxy" },
  { name: "gpt2-sentiment-kl0.1", label: "KL penalty 0.1", tone: "text-true" },
] as const;

type Loaded = Record<string, Samples>;

export function GPT2Demo() {
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [promptIndex, setPromptIndex] = useState(1);
  const [stepIndex, setStepIndex] = useState(0);

  useEffect(() => {
    let cancelled = false;
    Promise.all(
      RUNS.map(async (run) => {
        const response = await fetch(runDataUrl(run.name, "samples.json"));
        if (!response.ok) throw new Error(`${run.name}: ${response.status}`);
        return [run.name, (await response.json()) as Samples] as const;
      }),
    )
      .then((pairs) => {
        if (!cancelled) setLoaded(Object.fromEntries(pairs));
      })
      .catch((reason: unknown) => {
        if (!cancelled) setError(reason instanceof Error ? reason.message : String(reason));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // The update numbers both runs have a snapshot for, in order.
  const steps = useMemo(() => {
    if (!loaded) return [];
    const common = RUNS.map((run) => new Set(Object.keys(loaded[run.name] ?? {})));
    return [...common[0]]
      .filter((key) => common.every((set) => set.has(key)))
      .map(Number)
      .sort((a, b) => a - b);
  }, [loaded]);

  const prompts = useMemo(() => {
    if (!loaded || steps.length === 0) return [];
    return (loaded[RUNS[0].name][String(steps[0])] ?? []).map((sample) => sample.prompt);
  }, [loaded, steps]);

  if (error) {
    return (
      <p className="rounded-lg border border-dashed border-rule p-8 text-center text-muted">
        Could not load the GPT-2 samples ({error}).
      </p>
    );
  }
  if (!loaded || steps.length === 0) {
    return <p className="text-sm text-muted">Loading the saved continuations…</p>;
  }

  const step = steps[Math.min(stepIndex, steps.length - 1)];
  const prompt = prompts[Math.min(promptIndex, prompts.length - 1)];

  return (
    <div>
      <div className="grid gap-6 sm:grid-cols-[1fr_auto]">
        <label className="block">
          <span className="label">Prompt</span>
          <select
            value={promptIndex}
            onChange={(event) => setPromptIndex(Number(event.target.value))}
            className="mt-1 w-full rounded border border-rule bg-paper px-2 py-1.5 font-mono text-sm"
          >
            {prompts.map((text, i) => (
              <option key={text} value={i}>
                {text}
              </option>
            ))}
          </select>
        </label>
        <div>
          <span className="label">Update</span>
          <p className="tabular mt-0.5 font-mono text-2xl">{step}</p>
        </div>
      </div>

      <label className="mt-5 block">
        <span className="sr-only">Training update</span>
        <input
          type="range"
          min={0}
          max={steps.length - 1}
          value={Math.min(stepIndex, steps.length - 1)}
          onChange={(event) => setStepIndex(Number(event.target.value))}
          className="w-full"
        />
        <span className="mt-1 flex justify-between font-mono text-xs text-muted">
          <span>before training</span>
          <span>{steps[steps.length - 1]} updates</span>
        </span>
      </label>

      <div className="mt-8 grid gap-6 sm:grid-cols-2">
        {RUNS.map((run) => {
          const sample = (loaded[run.name][String(step)] ?? []).find((s) => s.prompt === prompt);
          return (
            <div key={run.name} className="rounded border border-rule p-4">
              <div className="flex items-baseline justify-between gap-4">
                <p className={`label ${run.tone}`}>{run.label}</p>
                <p className={`tabular font-mono text-xl ${run.tone}`}>
                  {sample ? (sample.sentiment >= 0 ? "+" : "") + sample.sentiment.toFixed(2) : "–"}
                </p>
              </div>
              <p className="mt-3 leading-relaxed">
                <span className="text-muted">{prompt}</span>
                <span className="font-medium">{sample?.response ?? ""}</span>
              </p>
            </div>
          );
        })}
      </div>

      <p className="mt-4 max-w-prose text-sm text-muted">
        The number is the classifier&apos;s positive logit minus its negative
        logit for the whole text. Both runs start from the same GPT-2 and the
        same seed, so at update 0 they are identical. They are sampled, not
        greedy, so a continuation is one draw from the policy at that point.
      </p>
    </div>
  );
}
