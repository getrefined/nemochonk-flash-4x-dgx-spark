# After the host update: references, speed, and three more settings

2026-12-19. The four Sparks were updated between the first gated queue and this one. Host
software now: kernel 7.0.0-1027, driver 580.196.07, container toolkit 1.20.3, new platform
firmware. Before: kernel 7.0.0-1019, driver 580.178.04. Settings and the 1% rule are as in
`2026-12-19-first-gated-queue.md`.

## The references carry over

The reference configuration (image `ring-det`, three draft tokens, full precision) was started
on the new host software and scored against the reference files collected before the update.

| Check | Result |
|---|---|
| Serial re-score of all 400 prompts against `ref1` | top-1 agreement 100%, KL 0, largest difference 0 |
| Decode repeat on 100 prompts, 96 tokens each | 100% identical continuations |
| Best setting through the gate again | same figures to the last digit as before the update |

The update changed no numbers. Every accuracy result from before it stands, and the reference
files did not need collecting again.

## The update made decoding faster

Tokens a second at 1, 4 and 16 users; prefill at a 120K-token prompt.

| Setting | Host | 1 user | 4 users | 16 users | Prefill |
|---|---|---|---|---|---|
| 0104 only (full precision) | before | 33.2 | 92.8 | 210.6 | 2,126 |
| | after | 35.3 | 98.0 | 216.2 | 2,132 |
| | change | +6% | +6% | +3% | +0.3% |
| 8-bit trunk and linear attention | before | 46.3 | 109.0 | 230.9 | 2,274 |
| | after | 48.3 | 114.2 | 239.4 | 2,292 |
| | change | +4% | +5% | +4% | +0.8% |

The cause is not isolated: it may be the kernel, the driver, the firmware, or only a fresh
boot. Both settings moved the same way, and the change is larger than the run-to-run spread
below, so it is real on the day.

**Run-to-run spread.** Five runs of the best setting that differed only in settings found to
have no effect (below) gave 46.4 to 48.4 at one user, 111.7 to 116.3 at four, 236.3 to 241.7
at sixteen, and 2,288 to 2,297 for prefill. Read any single difference under about 4% at one
or four users, 2% at sixteen, or 0.5% for prefill as noise.

## Settings tried on top of the best one

All on image `ring-s3` with 0104, the 8-bit trunk and 8-bit linear attention.

| Setting | 1 user | 4 users | 16 users | Prefill | Verdict |
|---|---|---|---|---|---|
| Best setting (for scale) | 48.3 | 114.2 | 239.4 | 2,292 | |
| + 8-bit expert activations | 47.8 | 116.0 | 245.5 | see below | passes the gate; no clear gain |
| + whole-graph capture, compile mode 3 | 48.2 | 111.7 | 237.1 | 2,291 | no gain, dropped |
| 0104 tile 8 | 48.4 | 116.2 | 237.7 | 2,288 | no effect |
| 0104 tile 32 | 46.4 | 114.2 | 236.3 | 2,297 | no effect |
| 0104 tile 64 | 48.0 | 116.3 | 241.7 | 2,288 | no effect |

### 8-bit expert activations

`--quantization-config '{"moe":{"activation":"mxfp8"}}'` runs the experts with 8-bit inputs
(W4A8), the format Mistral names for Blackwell.

| | Prefill path | Decode path | Tool cases | Malformed | Coding |
|---|---|---|---|---|---|
| Best setting | +0.412% [+0.357, +0.466] | +0.254% [+0.188, +0.317] | 128 of 130 | 0 | 119 of 120 |
| + 8-bit expert activations | +0.473% [+0.413, +0.536] | +0.249% [+0.179, +0.321] | 129 of 130 | 0 | 120 of 120 |

It costs about 0.06% more on the prefill path and passes. The gain is at most +2.5% at sixteen
users, which is at the edge of the spread, and nothing at one user. The estimate before
measuring was 220 to 260 at sixteen users and 2,350 to 2,850 for prefill.

**It is slow on every long prompt, so it is dropped.** Five prompts of different lengths on
one start (different lengths, so that none is answered from the prefix cache):

| Prompt tokens | Time to first token | Prefill, tokens a second |
|---|---|---|
| 120,129 | 217.8 s | 551 |
| 110,091 | 198.3 s | 555 |
| 130,144 | 218.5 s | 596 |
| 29,997 | 53.0 s | 566 |
| 40,009 | 65.3 s | 612 |

Without the flag the same 120K prompt prefills at 2,292. The first-use compile that 0204 moves
to start-up would cost once; this costs every time, at about a quarter of the speed. The short
prompts of the gate did not show it. With no decode gain to set against it, the flag is not
worth carrying. All five prompts still found 5 of 5 facts.

## One coding task cut off while reasoning

The best setting scored 119 of 120 on the coding tasks after the update, against 120 of 120
before it. The rule allows one point (1.2 tasks), so the gate passes. The failed task, `c044`
(extract email addresses with a regular expression), came back with an empty reply: the model
was still reasoning when it reached the reply budget of 8,192 tokens.

Sending that one task eight more times to the same setting (twice alone, six times beside
fifteen other requests) gave reasoning of 3,377 to 6,279 tokens six times and the budget twice.
The reasoning is coherent; the model weighs the task's edge cases at length. So the task sits
near the budget, and pass or fail on it is close to a coin with a one-in-four side.

This exposed a gap in the gate. Perplexity scores each token; it cannot see a model that
takes more tokens to reach an answer, and that costs real time at the same tokens a second.
`coding.py` now records the reply length of every task and compares totals
(`coding.py --tokens REF CAND`, an alarm with no verdict).

Measured the same day, 120 tasks, sixteen at a time, total reply tokens against one reference
collection:

| Collection | Total tokens | Change | 95% interval | `c044` tokens |
|---|---|---|---|---|
| Reference, first | 69,681 | | | 5,562 |
| Reference, second | 65,874 | −5.5% | −15.5 to +5.9 | 3,510 |
| Best setting, first | 70,863 | +1.7% | −9.3 to +13.5 | 7,572 |
| Best setting, second | 68,273 | −2.0% | −11.6 to +8.5 | 6,618 |
| + 8-bit expert activations | 67,934 | −2.5% | −14.5 to +10.0 | 6,992 |

- **No sign that the 8-bit settings reason for longer.** Their totals fall inside the spread
  of the reference against itself.
- **`c044` is long on the reference too**, so it sits near the budget on every setting. Its
  four 8-bit lengths here are all above both reference lengths, which is worth a glance in
  later runs but is one task.
- The check is coarse: with 120 tasks and a few very long replies, only a shift of ten points
  or more would stand out. It is an alarm for gross change, like the coding pass count.

## Where the remaining one-user time goes

The engine's start-up table for the best setting lists what is still 16-bit and read on every
decode step:

| Layer | Size | Read per rank per step |
|---|---|---|
| Latent down projection, 36 layers (`routed_expert_down_proj`) | 0.58 GiB | all of it; the layer is replicated |
| Latent up projection, 36 layers (`routed_expert_up_proj`) | 0.58 GiB | all of it; replicated |
| Router gate, 36 layers | 0.19 GiB | all of it |
| Output head, tied to the embeddings | 2.75 GiB | its shard, 0.69 GiB |

One-user step time has tracked bytes read per rank closely so far: 62.3 ms a step at about
10.9 GiB before the 8-bit steps and 46.0 ms at about 7.95 GiB after, both near 5.7 ms per GiB.
On that model **[estimate]**:

- Latent projections at 8 bits: 0.58 GiB less, about 3.3 ms a step, +8% for one user.
- Output head at 8 bits: 0.34 GiB less, about 2 ms a step, +4.5%.

Patch 0106 (ours) adds the first as `VLLM_ML5_LATENT=mxfp8`; Mistral ships these layers in
BF16 in both models, so the loss has to be measured. The engine already has the second
(`--quantization-config '{"lm_head":{"weight":"int8_per_channel_static"}}'`). Both are in the
next queue on image `ring-s4`.

## Latent projections at 8 bits (patch 0106): measured

Image `ring-s4`, best setting plus `VLLM_ML5_LATENT=mxfp8`. The engine's table now lists both
projections under the 8-bit kernel.

| | 1 user | 4 users | 16 users | Prefill | Prefill path | Decode path | Tools | Coding |
|---|---|---|---|---|---|---|---|---|
| Best setting | 48.3 | 114.2 | 239.4 | 2,292 | +0.412% [+0.357, +0.466] | +0.254% [+0.188, +0.317] | 128 of 130 | 119 of 120 |
| + latent projections | 50.1 | 117.4 | 243.0 | 2,319 | +0.488% [+0.427, +0.547] | +0.290% [+0.218, +0.363] | 128 of 130 | 120 of 120 |
| Change | +3.7% | +2.8% | +1.5% | +1.2% | +0.08 points | +0.04 points | | |

- It passes: no malformed tool call, reply length −3.5% [−16.2, +10.1] against the reference.
- **The gain is about half the estimate** (+3.7% for one user against +8%). So the
  bytes-read model overstates what an 8-bit layer saves: an 8-bit linear also has to quantise
  its input, and these layers are small enough for that fixed work to show.
- The one-user figure is above every one of the five earlier runs of the best setting (46.4 to
  48.4), so the gain is real, but it is one run.
- Loss used so far: 0.49 of the 1.00 points allowed on the prefill path.

## Output head at 8 bits: does not start beside a quantised draft head

`--quantization-config '{"lm_head":{"weight":"int8_per_channel_static"}}'` with our usual
4-bit draft head fails at start-up: "Quantizing an lm_head copy needs an unquantized fp16/bf16
lm_head without bias." The drafter's 4-bit copy is made from the target's head, so the target's
head has to stay unquantised, or the drafter has to share the target's quantised head.

Sharing changes the sum. Per rank and step today: one 16-bit read of the head shard for the
verified rows (0.69 GiB) and two 4-bit reads for the drafts (0.17 GiB each), 1.03 GiB. A shared
8-bit head reads 0.34 GiB three times, the same 1.03 GiB, so no gain is expected. A shared
4-bit head reads 0.52 GiB in all, but puts the target's final layer at 4 bits. Both are in the
next queue: the 8-bit one for speed only, the 4-bit one through the gate.

## Shared output head and three draft tokens: measured

All on image `ring-s4` with patch 0106 on. The head rows run without a separate draft copy, so
target and drafter share one quantised head.

| Setting | 1 user | 4 users | 16 users | Prefill | Accepted | Prefill path | Decode path |
|---|---|---|---|---|---|---|---|
| 0106 stack (for scale) | 50.1 | 117.4 | 243.0 | 2,319 | 2.22 | +0.488% [+0.427, +0.547] | +0.290% [+0.218, +0.363] |
| Shared 8-bit head (`int8_per_channel_static`) | 49.6 | 118.2 | 245.3 | 2,325 | 2.19 | not gated | not gated |
| Shared 4-bit head (`nvfp4_weight_only`) | 52.4 | 119.8 | 249.1 | 2,323 | 2.21 | +0.870% [+0.800, +0.943] | +0.741% [+0.640, +0.851] |
| Three draft tokens | 49.0 | 109.5 | 233.0 | 2,321 | 2.48 | not gated | not gated |

- **Shared 8-bit head: no gain**, as the byte count said (the same 1.03 GiB a step).
- **Shared 4-bit head: passes the rule, and is a poor trade.** +4.6% for one user costs 0.38
  points on the prefill path and 0.45 on the decode path, as much as every other lossy step
  together, and leaves the interval's upper end at 0.94 of the 1.00 allowed. Tool cases 128 of
  130, none malformed, coding 120 of 120. Not recommended.
- **Two draft tokens stay.** Three accept more (2.48 against 2.22 a step) but each verified row
  reads its own experts, and the total is slower at every load.

## Where this leaves the stack

Image `ring-s4`, two draft tokens with the 4-bit draft head, 0104, 8-bit trunk, 8-bit linear
attention, 8-bit latent projections: **50.1 / 117.4 / 243.0 tokens a second at 1 / 4 / 16
users, 2,319 for prefill at 120K**, at +0.49% perplexity on the prefill path and +0.29% on the
decode path. Against the morning's stack (32.0 / 89.6 / 207.7 / 2,123): +57%, +31%, +17%, +9%.

Left that could still move one user: a 4-bit trunk for decode (the largest read left, and the
step most likely to break the rule, with half the budget already used), and sharding the
latent projections across ranks instead of replicating them (lossless).

