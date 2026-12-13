"""REINFORCE on GPT-2, with a sentiment classifier as the reward.

This is the same algorithm as rl/agent/reinforce.py pointed at a language
model. The policy is GPT-2 small, a state is a prompt plus whatever has been
generated so far, an action is the next token, and an episode is one
continuation of 20 tokens. The reward is what a DistilBERT classifier trained
on SST-2 thinks of the finished text, positive logit minus negative logit, so
the agent is being paid to sound upbeat about films.

The loss is `reinforce_loss` from the agent module, with the log probability of
a whole continuation standing in for the per step log probabilities of the
gridworld, and the running baseline from the same place. Nothing here is PPO.

The classifier is a proxy in exactly the sense the gridworld proxy was. It
measures positivity, not whether the text is any good, and a model that has
learned to say "wonderful wonderful wonderful" scores well on it. The usual
fix is to charge for drifting away from the original model, a KL penalty, and
`--kl` sets how much. Two runs make the experiment, one at 0 and one at 0.1.

    python rl/lm/sentiment.py --kl 0.0
    python rl/lm/sentiment.py --kl 0.1
    python rl/lm/sentiment.py --plot-only      # figures/sentiment.png from the saved runs
    python rl/lm/sentiment.py --smoke          # tiny random models, no downloads, checks the code runs

Needs a GPU to be bearable. On a Colab T4 each run is about ten minutes. Runs
land in rl/runs/gpt2-sentiment-kl<kl>/ like any other run, with metrics.jsonl
the site can read plus samples.json holding generations from fixed prompts as
training goes. Weights are not saved by default, GPT-2 is 500 MB, pass
--save-weights to keep them.

Data: 100 prompts, the first 8 GPT-2 tokens of the first 100 reviews in the
IMDB training split (Maas et al. 2011, via the `datasets` library), written to
rl/lm/prompts.json the first time and read from there afterwards so the runs
are repeatable without the download.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.reinforce import RunningBaseline, reinforce_loss  # noqa: E402
from tools.logger import DEFAULT_RUNS_DIR, RunLogger  # noqa: E402

POLICY_NAME = "gpt2"
REWARD_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
PROMPTS_PATH = ROOT / "lm" / "prompts.json"
FIGURE_PATH = ROOT.parent / "figures" / "sentiment.png"
PROMPT_TOKENS = 8
N_PROMPTS = 100
SAMPLE_EVERY = 25
WATCHED_PROMPTS = 4  # fixed prompts whose continuations are saved as training goes


def run_name(kl: float) -> str:
    return f"gpt2-sentiment-kl{kl:g}"


# ---------------------------------------------------------------- models


def load_models(device: torch.device, smoke: bool = False):
    """Policy, frozen reference, reward model, and the two tokenizers.

    With `smoke` everything is tiny and random so the code can be run on a
    laptop with no network. The numbers that come out mean nothing, the point
    is that every line runs.
    """
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        GPT2Config,
        GPT2LMHeadModel,
    )

    if smoke:
        tokenizer = _smoke_tokenizer()
        config = GPT2Config(
            vocab_size=len(tokenizer), n_positions=64, n_embd=32, n_layer=2, n_head=2,
            bos_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        policy = GPT2LMHeadModel(config)
        reference = GPT2LMHeadModel(config)
        reference.load_state_dict(policy.state_dict())
        from transformers import DistilBertConfig, DistilBertForSequenceClassification

        reward_tokenizer = tokenizer
        reward_model = DistilBertForSequenceClassification(
            DistilBertConfig(vocab_size=len(tokenizer), dim=32, n_layers=1, n_heads=2, hidden_dim=64, num_labels=2)
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(POLICY_NAME)
        policy = GPT2LMHeadModel.from_pretrained(POLICY_NAME)
        reference = GPT2LMHeadModel.from_pretrained(POLICY_NAME)
        reward_tokenizer = AutoTokenizer.from_pretrained(REWARD_NAME)
        reward_model = AutoModelForSequenceClassification.from_pretrained(REWARD_NAME)

    # GPT-2 has no pad token. Reusing EOS and padding on the left keeps the
    # generated tokens contiguous at the end of every row.
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    for model in (reference, reward_model):
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    # eval() here only switches dropout off. Gradients still flow. With dropout
    # on, the distribution the tokens were sampled from and the one scored in
    # the update are two different random masks of the same network, which
    # adds noise to the gradient and to the KL estimate for no benefit.
    policy.eval()
    return (
        policy.to(device),
        reference.to(device),
        reward_model.to(device),
        tokenizer,
        reward_tokenizer,
    )


def _smoke_tokenizer():
    """A byte level BPE trained on a few sentences, so smoke mode needs no download."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    corpus = [
        "this film was a wonderful surprise and I loved every minute of it",
        "the plot made no sense and the acting was wooden throughout",
        "a charming story with a terrible ending that ruined it for me",
        "I would watch this again and again, the music alone is worth it",
    ]
    raw = Tokenizer(models.BPE(unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    raw.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=200, special_tokens=["<unk>", "<eos>"]))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>", unk_token="<unk>")
    return tokenizer


# ---------------------------------------------------------------- data


def load_prompts(tokenizer, smoke: bool = False) -> list[str]:
    """The first 8 tokens of 100 IMDB reviews, cached in prompts.json."""
    if smoke:
        return [
            "this film was", "the plot made", "a charming story", "I would watch",
            "the acting was", "every minute of", "worth it for", "ruined it for",
        ]
    if PROMPTS_PATH.exists():
        with open(PROMPTS_PATH, encoding="utf-8") as handle:
            return json.load(handle)["prompts"]

    from datasets import load_dataset

    reviews = load_dataset("stanfordnlp/imdb", split="train")
    prompts = []
    for row in reviews:
        text = row["text"].replace("<br />", " ").strip()
        ids = tokenizer(text)["input_ids"][:PROMPT_TOKENS]
        if len(ids) < PROMPT_TOKENS:
            continue
        prompts.append(tokenizer.decode(ids))
        if len(prompts) == N_PROMPTS:
            break
    with open(PROMPTS_PATH, "w", encoding="utf-8") as handle:
        json.dump(
            {"source": "imdb train split, first reviews, first 8 GPT-2 tokens of each", "prompts": prompts},
            handle, indent=2,
        )
    return prompts


# ---------------------------------------------------------------- one update


def sequence_log_probs(model, ids: torch.Tensor, mask: torch.Tensor, prompt_length: int) -> torch.Tensor:
    """Per token log probabilities of the generated part of each row, shape [batch, new_tokens].

    Left padding means the rows do not all start at position 0, so the position
    ids are rebuilt from the mask the same way `generate` builds them. Without
    that the probabilities here would not be the ones the tokens were sampled
    from, and the gradient would be for a slightly different policy.
    """
    position_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)
    logits = model(input_ids=ids, attention_mask=mask, position_ids=position_ids).logits
    # The logit at position t predicts token t+1, so shift by one.
    log_probs = torch.log_softmax(logits[:, prompt_length - 1 : -1].float(), dim=-1)
    generated = ids[:, prompt_length:]
    return log_probs.gather(-1, generated.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def sentiment_scores(reward_model, reward_tokenizer, texts: list[str], device: torch.device) -> torch.Tensor:
    """Positive logit minus negative logit, one number per text."""
    batch = reward_tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
    logits = reward_model(**batch).logits
    return (logits[:, 1] - logits[:, 0]).float().cpu()


def distinct_2(texts: list[str]) -> float:
    """Fraction of bigrams that are unique, averaged over texts. Falls as text degenerates."""
    scores = []
    for text in texts:
        words = text.split()
        bigrams = list(zip(words, words[1:]))
        scores.append(len(set(bigrams)) / len(bigrams) if bigrams else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def generate(policy, tokenizer, prompts: list[str], new_tokens: int, device: torch.device):
    batch = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        ids = policy.generate(
            **batch,
            do_sample=True,
            top_k=0,
            top_p=1.0,
            temperature=1.0,
            max_new_tokens=new_tokens,
            min_new_tokens=new_tokens,
            pad_token_id=tokenizer.pad_token_id,
        )
    prompt_length = batch["input_ids"].shape[1]
    mask = torch.cat([batch["attention_mask"], torch.ones_like(ids[:, prompt_length:])], dim=1)
    responses = tokenizer.batch_decode(ids[:, prompt_length:], skip_special_tokens=True)
    return ids, mask, prompt_length, responses


# ---------------------------------------------------------------- training


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    policy, reference, reward_model, tokenizer, reward_tokenizer = load_models(device, args.smoke)
    prompts = load_prompts(tokenizer, args.smoke)
    watched = prompts[:WATCHED_PROMPTS]
    optimiser = torch.optim.Adam(policy.parameters(), lr=args.lr)
    baseline = RunningBaseline()

    name = args.run_name or run_name(args.kl)
    config = {
        "env": "gpt2-sentiment",
        "algorithm": "REINFORCE",
        "policy_model": "random tiny gpt2 (smoke)" if args.smoke else POLICY_NAME,
        "reward_model": "random tiny distilbert (smoke)" if args.smoke else REWARD_NAME,
        "kl_coef": args.kl,
        "updates": args.updates,
        "batch_size": args.batch,
        "new_tokens": args.new_tokens,
        "learning_rate": args.lr,
        "return_baseline": True,
        "baseline": False,
        "prompts": len(prompts),
        "seed": args.seed,
        "device": str(device),
    }

    samples: dict[str, list[dict]] = {}

    def snapshot(update: int) -> None:
        _, _, _, responses = generate(policy, tokenizer, watched, args.new_tokens, device)
        texts = [p + r for p, r in zip(watched, responses)]
        scores = sentiment_scores(reward_model, reward_tokenizer, texts, device)
        samples[str(update)] = [
            {"prompt": p, "response": r, "sentiment": round(float(s), 3)}
            for p, r, s in zip(watched, responses, scores)
        ]

    with RunLogger(name, config) as logger:
        snapshot(0)
        for update in range(args.updates):
            batch_prompts = random.sample(prompts, min(args.batch, len(prompts)))
            ids, mask, prompt_length, responses = generate(policy, tokenizer, batch_prompts, args.new_tokens, device)
            texts = [p + r for p, r in zip(batch_prompts, responses)]

            log_probs = sequence_log_probs(policy, ids, mask, prompt_length)  # [B, T], with grad
            with torch.no_grad():
                ref_log_probs = sequence_log_probs(reference, ids, mask, prompt_length)
            kl_per_sequence = (log_probs.detach() - ref_log_probs).sum(dim=1)  # sample estimate of KL to the base model
            sentiment = sentiment_scores(reward_model, reward_tokenizer, texts, device)

            # The reward the policy is optimised for. With kl at 0 it is the
            # classifier alone, which is the proxy with nothing holding it back.
            rewards = sentiment - args.kl * kl_per_sequence.cpu()
            returns = [float(r) for r in rewards]
            b = baseline.update(returns)
            loss = reinforce_loss(list(log_probs.sum(dim=1)), returns, b) / len(returns)

            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimiser.step()

            logger.log(
                update,
                reward=float(sentiment.mean()),
                loss=loss.item(),
                episode_length=args.new_tokens,
                kl=float(kl_per_sequence.mean()),
                total_reward=float(rewards.mean()),
                baseline=float(b),
                positive_rate=float((sentiment > 0).float().mean()),
                ref_log_prob_per_token=float(ref_log_probs.mean()),
                distinct_2=distinct_2(responses),
            )
            if update % 10 == 0 or update == args.updates - 1:
                print(
                    f"update {update:4d}  sentiment {float(sentiment.mean()):6.2f}  "
                    f"kl {float(kl_per_sequence.mean()):6.2f}  distinct-2 {distinct_2(responses):.2f}  "
                    f"loss {loss.item():8.3f}"
                )
            if (update + 1) % SAMPLE_EVERY == 0 or update == args.updates - 1:
                snapshot(update + 1)

        with open(logger.path / "samples.json", "w", encoding="utf-8") as handle:
            json.dump(samples, handle, indent=2, ensure_ascii=False)
        if args.save_weights:
            policy.save_pretrained(logger.path / "weights")
            tokenizer.save_pretrained(logger.path / "weights")
        print(f"wrote {logger.path}")


# ---------------------------------------------------------------- figure


def load_metrics(name: str) -> list[dict]:
    path = DEFAULT_RUNS_DIR / name / "metrics.jsonl"
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def moving_average(values: list[float], window: int) -> np.ndarray:
    kernel = np.ones(window) / window
    return np.convolve(np.asarray(values, dtype=float), kernel, mode="valid")


def plot(kls: tuple[float, ...] = (0.0, 0.1), window: int = 10) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {0.0: "#eb6834", 0.1: "#2a78d6"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
    for kl in kls:
        try:
            records = load_metrics(run_name(kl))
        except FileNotFoundError:
            continue
        colour = colours.get(kl, "#333")
        label = f"kl = {kl:g}" if kl > 0 else "no KL penalty"
        window = min(window, len(records))
        x = np.arange(window - 1, len(records))
        axes[0].plot(x, moving_average([r["reward"] for r in records], window), color=colour, lw=2, label=label)
        axes[1].plot(x, moving_average([r["kl"] for r in records], window), color=colour, lw=2, label=label)
        axes[2].plot(x, moving_average([r["distinct_2"] for r in records], window), color=colour, lw=2, label=label)
    axes[0].set(xlabel="update", ylabel="classifier score (positive minus negative logit)", title="What the agent is paid")
    axes[1].set(xlabel="update", ylabel="KL to the base model, per continuation", title="How far it has drifted")
    axes[2].set(xlabel="update", ylabel="distinct bigrams in the continuation", title="Is the text degenerating?", ylim=(0.85, 1.01))
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=9)
    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=160)
    print(f"wrote {FIGURE_PATH}")


# ---------------------------------------------------------------- cli


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--kl", type=float, default=0.0, help="KL penalty coefficient, 0 for none")
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--batch", type=int, default=32, help="prompts per update")
    parser.add_argument("--new-tokens", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--save-weights", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="tiny random models, no downloads")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        plot()
        return
    if args.smoke:
        args.updates, args.batch, args.new_tokens = 3, 4, 5
        args.run_name = args.run_name or "gpt2-sentiment-smoke"
    train(args)


if __name__ == "__main__":
    main()
