# Epic 07 — Speculative decoding

## Goal

Let a small draft model guess the next tokens and have the main model check them all in one pass. One pass over
several tokens is cheaper than several passes, so correct guesses save time. The output must keep the main
model's distribution, and greedy output must stay the same text.

| PR | Delivered |
|---|---|
| #165 | `speculative_generate`, and `--draft` for `uinfer run` and `uinfer bench` |

## How to use it

Fetch the larger model with `scripts/fetch_model.sh --with 1.5b`, then:

```
./build/release/bin/uinfer run --model models/Qwen2.5-1.5B-Instruct --quant int8-dot \
  --draft models/Qwen2.5-0.5B-Instruct --draft-quant int8-dot --spec-k 2 \
  --prompt "Explain in two sentences what a hash table is." -n 128
```

`--spec-k` sets how many tokens the draft guesses in a round (default 4). At the end `run` reports how many guesses
were accepted. Both models need the same vocabulary size and run on the same backend.

## How it works

Both models read the prompt, and the main model chooses the first token. Then each round goes like this:

1. **Guess.** The draft samples up to k tokens, one after the other, from its own probabilities q.
2. **Check.** The main model runs once over the newest token and all guesses. That gives its probabilities p for
   every guess and for the token after the last one.
3. **Accept or replace.** Guess x is accepted with probability min(1, p(x) / q(x)). At the first rejection, a
   replacement is drawn from max(0, p − q), scaled to sum to 1, and the round ends. When all guesses are accepted, the
   main model adds one more token.
4. **Roll back.** `KVCache::truncate` removes the rejected positions from both caches.

Each round therefore gives at least one token, and at most k + 1.

**Why the distribution stays the same.** The draft proposes x with probability q(x), so x comes out as an accepted
guess with probability min(p(x), q(x)). What is missing to p(x) is max(0, p(x) − q(x)), and that is what the
replacement is drawn from. p and q are the probabilities after temperature and top-p.

With `--temp 0` both distributions hold a single token. A guess is accepted exactly when the main model would have
chosen it too.

## Decisions

- **Two random numbers for every check,** also when the second isn't needed. The same seed then gives the same tokens.
- **A failed pass changes nothing.** Both caches go back to where the round began, and the round can be repeated.
- **The draft reads the prompt before the first token.** Otherwise its share would count as time spent decoding.
- **No guesses beyond the end.** A round guesses fewer tokens when fewer are left to generate.

## How it is checked

- `Spec.DistributionPreserved` and `Spec.DistributionPreservedWithTopP` compare samples with the main model's
  distribution in a chi-square test. `Spec.DistributionCheckRejectsWrongRules` shows that the test notices two wrong
  rules: accepting everything, and drawing the replacement from p.
- `Spec.GreedyEqualsTargetGreedy` compares greedy output with the main model's own.
- `Spec.RollbackKeepsCachesConsistent` and `Spec.RoundThatFailsChangesNothing` check the caches.

## Results

Qwen2.5-1.5B-Instruct with the 0.5B as draft, both `int8-dot`, two guesses per round (#165): the same tokens as the
1.5B alone for three prompts. 163 of 215 guesses were accepted, 76%.

**No speedup is claimed yet.** The limit is `SPEC_SPEEDUP_MIN`: with the best k, decoding has to be at least 1.3 times
as fast as the main model alone. `uinfer-bench --suite spec --check-gates` measures it for k from 2 to 8 over eight chat
prompts (#172). It has not run on an idle machine.

## Known limits

- **The same greedy text is guaranteed only on `ref`.** On other backends a logit can depend slightly on how many tokens
  share a pass, so two almost equal logits may be decided differently.
- With a temperature above 0 the distribution is the same, but the tokens differ from a run without a draft, because
  random numbers are used differently.
- A bad draft makes decoding slower, not wrong.
- Both models and both caches are in memory.
- `chat` and `serve` have no `--draft`.
