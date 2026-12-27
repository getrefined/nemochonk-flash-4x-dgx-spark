# `s13`: drafts copied from the conversation

2026-12-27. One patch on top of `s12` (`0123`), measured on four DGX Sparks through a 200G switch, GPU clock uncapped.

When a model edits a file, most of its reply is already in the prompt. `s13` uses that when one request runs alone:

1. The scheduler keeps hashes of every run of 16 tokens in the request. If the last 16 have appeared before, the next step gets 24 drafts instead of 2.
2. The worker copies those 24 tokens from the earlier place, with vLLM's suffix matcher. It searches the request's own conversation only.
3. The model verifies them in one step of 25 rows. A step takes about 50 ms when most steps are copies, against about 26 ms with 2 drafts, so a copy pays off
   from roughly 4 accepted tokens.

The step size is chosen before the previous step's tokens are known (asynchronous scheduling), so copying starts and stops one step late.
The MTP head still reads every step, to keep its own cache complete.

## Choosing the rule

Fifteen recorded replies were replayed with different rules. Copying 24 tokens after 12 to 16 matching ones was best; more elaborate matching (staying near the
previous source) gained nothing. Live, 12 tokens cost new code a few percent, so `s13` waits for 16. New code can still be slightly slower.

## A side effect: larger KV blocks

Linear-attention layers keep one extra convolution input for each draft token, to undo rejected drafts. With 24 drafts that state is larger, and vLLM
raised the KV block size to 896 tokens to match. Prefix-cache hits then landed only on multiples of 896, and follow-up turns
went from 0.95 to about 1.07 s. `--prefix-match-unit 128` allows hits inside a block and brings them back to 0.96 s.

## Speed

One user, thinking off, tokens a second. `s12` at temperature 0; the others at 0 / 1.

| Task | `s12`, GPTQ codes | `s13`, GPTQ codes | `s13` (the default) |
|---|---:|---:|---:|
| One change in a 300-line file | 107 to 110 | 297 / 303 | 285 / 218 |
| Rename in a 120-line file | 104 to 108 | 181 / 192 | 184 / 182 |
| Type hints, 150 lines | 96 to 101 | 148 / 120 | 137 / 90 |
| Diff only | 90 to 97 | 88 / 93 | 74 / 80 |
| New code, three tasks | 90 to 97 | 85 to 95 / 83 to 93 | 79 to 85 / 76 to 89 |

These tasks were not run on the `s12` default. Single runs; replies differ between runs, and the gain follows how much of the reply is copied.
One user on mixed prompts, 4 and 16 users, and prompt reading are in the README; they match `s12` within run-to-run spread.

## Accuracy gate (against the BF16 reference)

| Check | `s13` (default) | with the GPTQ codes |
|---|---|---|
| Prefill path | +0.481% [+0.422, +0.541] | +0.530% [+0.466, +0.592] * |
| Decode path, one at a time | +0.267% [+0.206, +0.329] | +0.352% [+0.276, +0.429] |
| Decode path, 8 at a time | +0.289% [+0.222, +0.351] | +0.350% [+0.271, +0.427] * |
| Tool calls (reference 128 of 130) | 128 | 128 |
| Coding, 120 tasks | 120 | 120 |
| Five facts at 30K and 120K tokens | 5 of 5, 5 of 5 | 5 of 5, 5 of 5 * |

\* Measured on a test version that copied after 12 matching tokens instead of 16.

## Are the copied steps themselves right?

The gate may rarely copy, so the copied steps were tested separately. A request beside others never copies, which gives a comparison on the same server.

- **Temperature 0.** 25 continuations from inside a copied file, 160 tokens each. With copying, 5 to 6 of them changed at some point; two runs without
  copying differed in 4 to 7. Every change was between two close candidates (log-probabilities within 0.44). Log-probabilities moved by 0.015 to 0.024 on average, against
  0.013 to 0.016 between two runs without copying.
- **Temperature 1.** A log of dice rolls repeats the same words and then needs a random digit, so each copy proposes an old digit. Over 4,066 rolls the copied
  digit came up 16.55% of the time; the model's own probabilities for those rolls gave 16.76% (-0.4 standard errors). Without copying: 16.24% against 16.72% over 4,102 rolls.
  Three earlier, smaller runs that shared their random seeds had suggested a bias (up to -2.4 standard errors); this test was made to settle it.
