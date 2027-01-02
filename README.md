# nemochonk-flash-4x-dgx-spark

## The short version

**Mistral 5 Flash (422B) on four NVIDIA DGX Sparks, with its full 1M-token context.** Two to three times as fast as
Mistral's weights run untuned, for about half a percent of accuracy.

| Tokens a second | Untuned | **Default** | **With [our codes](#what-are-our-codes)** |
|---|---|---|---|
| **1 user** | 28 | **81** | **90** |
| **4 users, total** | 76 | **183** | **191** |
| **16 users, total** | 165 | **339** | **350** |
| **Reading a 46K prompt** | 2,316 | **5,090** | **5,080** |
| **Accuracy loss, reading / writing** | none | 0.55% / 0.26% | 0.55% / 0.32% |
| **Extra download** | none | none | [15 GB](https://huggingface.co/therefineryjsy/NemoChonk-Flash-422B-A24B-Decode-Codes-4x-DGX-Spark) |

- **Our codes** are optional, smaller copies of some of the weights that make writing faster: **[get them from Hugging Face](https://huggingface.co/therefineryjsy/NemoChonk-Flash-422B-A24B-Decode-Codes-4x-DGX-Spark)**.
- **`s25.1` is the current version: `s25` plus a fix for tool calls that never end. Rebuild if you use tools** ([details](#what-s251-fixes)).
- **What `s25` brought.** Prompts from about 3,500 tokens are read about 20% faster than with `s23`, and one user gets about 2% more writing speed ([details](#what-s25-adds)). It keeps less conversation in memory: about 1.37 million tokens in all, instead of about 2 million.
- **`s21` and later are tested on a switch only.** On a ring with no switch, use `s20`.
- **Do not use anything before `s19.1` for tool calls.** Older versions could garble them or never finish them ([details](#what-s19-fixes)).
- **You need** four DGX Sparks, joined in a [ring](#start-here) with no switch or through a [switch](#using-a-switch) that supports RoCE, and Mistral's weights
  ([`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)). A 100G switch works
  too: we measured writing 3 to 9% slower and prompt reading about 15% slower.

Our two columns are `s25`, timed on freshly restarted Sparks. All measured on the same Sparks through a 200G switch, with no GPU clock limit. Both setups passed
the full accuracy check. Accuracy loss is the rise in perplexity against Mistral's weights.

## What are our codes?

They are smaller copies of some of Flash's weights, which the engine uses while it writes. They are optional, and we made them ourselves:
**[download them from Hugging Face](https://huggingface.co/therefineryjsy/NemoChonk-Flash-422B-A24B-Decode-Codes-4x-DGX-Spark)** (15 GB in total, 3.9 GB for each Spark).

**Why they are faster.** For every step it writes, a Spark has to read the weights from memory, and that is what limits its speed. Smaller
weights take less time to read.

| | Default | With our codes |
|---|---|---|
| Size of each weight copy | 6 bits | 5 bits, and 4 bits in 40 of the 276 layers |
| How they are made | Rounded when the engine starts | Made in advance with GPTQ |
| Extra download | None | 15 GB |
| One user | 81 tok/s | 90 tok/s |

**Why they lose so little.** Simple rounding treats each weight on its own. GPTQ rounds them one after another and adjusts the remaining
weights to make up for the error so far, using real inputs recorded from the model. That is how 4 and 5 bits stay close to the accuracy of 6.

**Credit.** Using separate, smaller weights for writing was published earlier, on 2026-12-18, by
[`ericlewis/spark-nemochonk`](https://github.com/ericlewis/spark-nemochonk), with plain 4-bit copies. Our part is the GPTQ rounding to 4 and 5 bits.

**What they do not change.** Prompts are still read with the 8-bit weights, and the experts stay exactly as Mistral shipped them. You still
need Mistral's original weights.

**To use them,** put each Spark's file (`codes-rank<r>-of-4.safetensors`) in the same directory path on every Spark, then:

```bash
DECODE_CODES=/home/you/m5f/codes deploy/serve-fast.sh start
```

The build command for the image is in [image/opt](image/opt/README.md).

## How we got here

The default setup only, without our codes. Tokens a second in total.

| Version | What changed | 1 user | 4 users | 16 users | Reading a 120K prompt |
|---|---|---|---|---|---|
| As shipped | Mistral's weights, untuned | 28 | 76 | 165 | 2,080 |
| Tuned | Full precision, better settings (ring, clock capped) | 35 | 98 | 216 | 2,132 |
| `s8` | 8-bit dense layers, faster experts, a switch, no clock cap | 55 | 122 | 242 | 2,826 |
| `s10` | 6-bit copies for writing | 66 | 134 | 252 | 2,827 |
| `s13` | Skips zeros in the experts, copies repeated text | 74 | 154 | 288 | 2,685 |
| `s19` | Tool call fixes, repeatable reading | 72 | 155 | 283 | 2,525 |
| `s20` | Quicker follow-up turns, repeatable writing | 70 | 155 | 278 | 2,520 |
| `s21` | Long prompts shared out, experts start early | 73 | 168 | 287 | 2,760 |
| `s22` | Prompts read the experts directly, less waiting for scores | 75 | 166 | 298 | 2,840 |
| `s23` | Sparse attention shared out by rows, one kernel for the experts | 80 | 180 | 339 | 3,790 |
| **`s25`** | **Shared experts by rows, 8-bit input for the recurrent layers, a word list for guesses** | **81** | **183** | **339** | **4,640** |

Each figure is the middle of repeated runs; some reading figures are single runs. `s19` was timed straight after a restart of the Sparks, `s20` later in the
day; `s19.1`, timed under the same conditions as `s20`, gave 70, 153 and 275, so `s20` does not write slower. `s21` was timed straight after a restart; `s20`, timed in the same session, gave 71, 161, 282 and 2,522. `s22` was also timed straight after a restart; `s21`, timed in the same session, gave 73, 170, 289 and 2,760. `s23` was timed straight after a restart too; `s22`, timed in the same session, gave 75, 167, 300 and 2,790. `s25` was timed straight after a restart as well; `s23`, timed in the same session, gave 79, 177, 340 and 3,830. There is no published `s24`: its one change is part of `s25`. [Every step on its own](#what-each-step-added) is further down.

## What `s25.1` fixes

**Rebuild to `s25.1` if you use Flash with tools, for example in a coding agent.** A tool call could run on without end, and the client only
showed a spinner. We met it in OpenCode on `s25`; the cause is the same in every earlier version.

- **Cause.** A call should be the tool's name, an `[ARGS]` marker, then the arguments. Now and then the model writes `write": {` and leaves the
  marker out. Unless a tool is marked `strict`, `mistral-common` 1.13.1 accepts any text as a name, and only the marker ends it. So the whole
  file counted as the name, and a reply may not stop inside a name.
- **Fix** (patch `0144`). A call must use one of the names the request offers, whether or not the client sets `strict`. Arguments are checked
  no more strictly than before. `VLLM_TOOL_NAMES=0` switches it off.
- **Checked.** Replayed with the real tokenizer, the old rule takes the faulty call whole and does not let it end; the new one refuses it right
  after `write`. 48 of 48 live calls without `strict` were correct, as they were on `s25`: the fault is rare. Speed is unchanged. Only the
  request parser differs from `s25`, so the accuracy figures below are those of `s25` and were not measured again.

If your client can send `strict: true`, do so: it also holds the arguments to the tool's schema. LiteLLM's `hosted_vllm/` route removes it;
its `openai/` route keeps it.

## What `s25` adds

**The shared experts are shared out by rows** (`0143`). When the Sparks share out a long prompt, each one now takes its own quarter of the tokens through the whole of a layer's
shared experts. Before, every Spark did a quarter of the work for all tokens, and they had to exchange results twice in each layer. Now they do so once.

**8-bit input for the recurrent layers** (`0142`). While a prompt is read, these layers round their input to 8 bits anyway. Doing that first lets them use a faster kernel.

**A word list for the guesses** (`0141`). The small draft model guesses the next tokens from a list of 65,536 common ones instead of all 262,144, which makes each guess cheaper.
Only the guesses are limited. The main model still picks from every token, so what it can write does not change.

| Tokens a second | `s23`, default | `s25`, default | `s23`, with codes | `s25`, with codes |
|---|---|---|---|---|
| 1 user | 79.3 | **81.0** | 87.2 | **89.5** |
| 4 users, total | 177 | **183** | 192 | **191** |
| 4 users, 32 different prompts, total | 173 | **177** | 186 | **186** |
| 16 users, total | 340 | **339** | 350 | **350** |
| Reading a 14K prompt | 4,000 | **4,870** | 3,920 | **4,810** |
| Reading a 46K prompt | 4,130 | **5,090** | 4,130 | **5,080** |
| Reading a 120K prompt (one run) | 3,830 | **4,640** | 3,840 | **4,620** |

Both versions one after the other on freshly restarted Sparks, through a 200G switch. Writing: the middle of six runs, three at temperature 0 and three at 1. The row with 32
prompts is the middle of two runs.

**Slower for rare names and codes.** Answers made mostly of unusual names or codes are written 4 to 9% slower than with `s23`, because the word list does not hold all their
pieces. Ordinary prose and code after prompts of 25K and 108K tokens were level or slightly faster. `DRAFT_WORDS=0` switches the list off.

**Accuracy.** The default setup passed the full check: +0.55% reading, +0.26% writing, +0.30% with 8 requests at once, 120 of 120 coding tasks. So did the setup with the codes:
+0.55%, +0.32% and +0.32%, 119 of 120. Neither had malformed tool calls, and both found five of five facts at 30K and 120K tokens. That check uses short prompts, so we also compared
long texts with `s23` (-0.02%, give or take 0.05%) and ran 360 coding tasks that each followed about 3,000 tokens of other code: 360 solved, against 358 without the change to the experts.

**Memory.** The shared experts by rows need 3.2 to 3.6 GiB more on each Spark. To make room, the conversation memory (`KV_GIB`) goes from 16 to 12 GiB a Spark. That holds
1,374,052 tokens, so one conversation of the full 1M tokens still fits. At least 12 GiB stayed free in these runs. Asking for the scores of many long prompts (`prompt_logprobs`) brings that down to about 10 GiB.
To get the old size back, start with `FFN_ROWS=0 KV_GIB=16`, which gives up most of the faster reading.

**Not tested on a ring.** `FFN_ROWS=0`, `FP8_INPUT=0` and `DRAFT_WORDS=0` switch the three changes off one by one.

## What `s23` adds

**Sparse attention is shared out by rows** (`0139`). Twelve layers use sparse attention: for every token they pick 2,048 earlier tokens to look at. When the Sparks shared
out a long prompt, each one still went through all of its tokens in these layers, with a quarter of the heads. Now each Spark takes a quarter of the tokens with all heads.
The longer the prompt, the more this saves.

**One kernel for the experts** (`0140`). In steps of up to 48 tokens, which is nearly all of the writing, a layer's experts took four kernels that waited for each other.
One kernel now does the whole job. This helps most with many users.

| Tokens a second | `s22`, default | `s23`, default | `s22`, with codes | `s23`, with codes |
|---|---|---|---|---|
| 1 user | 75.1 | **79.6** | 84.8 | **86.6** |
| 4 users, total | 167 | **180** | 183 | **192** |
| 4 users, 32 different prompts, total | 162 | **175** | 173 | **184** |
| 16 users, total | 300 | **339** | 312 | **352** |
| Reading a 14K prompt | 3,620 | **3,900** | 3,480 | **3,920** |
| Reading a 46K prompt | 3,440 | **4,130** | 3,450 | **4,110** |
| Reading a 120K prompt (one run) | 2,790 | **3,790** | 2,850 | **3,790** |

Both versions one after the other on freshly restarted Sparks, through a 200G switch. Writing: the middle of six runs, three at temperature 0 and three at 1. The row with 32
prompts is the middle of two runs and depends least on luck with drafted tokens. For one user on the default setup, about 4% of the gain comes from faster steps; the rest is
such luck. Prompts of about 600 tokens are read at the same speed as before.

With 16 prompts of about 40K tokens sent at once, all answers were finished in about 240 s, against 290 s with `s22` (two runs each).

**Accuracy.** The default setup passed the full check: +0.56% reading, +0.26% writing, +0.30% with 8 requests at once. So did the setup with the codes: +0.56%, +0.31% and
+0.37%. Neither had new malformed tool calls, both solved 120 of 120 coding tasks and found five of five facts at 120K tokens.
That check uses short prompts, so we also compared `s23` with `s22` at 5,806 places in human-written texts of 2,500 to 14,500 tokens: +0.13% (95% interval -0.32% to +0.57%).

**Memory.** About 2 GiB more on each Spark. With those 16 long prompts at once, at least 13 GiB stayed free.

**Not tested on a ring.** `ROW_ATTENTION=0` and `ONE_KERNEL=0` switch the two changes off one by one, which also gives their memory back.

## What `s22` adds

**Prompts read the experts directly** (`0138`). The experts' second matrix is stored by column, which suits writing. To read a prompt, the engine first turned the
experts it needed back into another layout. The prompt kernel now reads the columns as they are, so that step is gone.

| New tokens in the turn, on top of about 10,000 cached | First token, `s21` | First token, `s22` |
|---|---|---|
| 60 | 0.23 s | **0.19 s** |
| 240 | 0.39 s | **0.24 s** |
| 900 | 0.59 s | **0.45 s** |
| 1,800 | 0.80 s | **0.62 s** |

One user, with the codes.

**Less to read while writing** (also `0138`). In six layers, more than half of the channels are always zero. Those layers now keep a second copy without the zeros for
writing. It takes 1.8 GiB on each Spark; storing the experts' scales once instead of twice gives 1.5 GiB back.

**Less waiting for scores** (`0137`). The scores and draft picks now travel between the Sparks over the same direct route as the sums, instead of through NCCL.

| Tokens a second | `s21`, default | `s22`, default | `s21`, with codes | `s22`, with codes |
|---|---|---|---|---|
| 1 user | 73.2 | **75.2** | 81.7 | **84.6** |
| 4 users, total | 170 | **166** | 170 | **180** |
| 16 users, total | 289 | **298** | 295 | **310** |
| Reading a 46K prompt | 3,360 | **3,450** | 3,340 | **3,470** |
| Reading a 120K prompt (one run) | 2,760 | **2,840** | 2,760 | **2,850** |

Both versions one after the other on freshly restarted Sparks, through a 200G switch. Writing: the middle of six runs, three at temperature 0 and three at 1; the
46K prompt: three runs. Single runs with 4 users differ by more than the two versions do, so do not count on a gain there.

With the codes, `s22` passed the full accuracy check: +0.55% reading, +0.30% writing, +0.34% with 8 requests at once, no malformed tool calls, five of five facts
found at 30K and 120K, and 120 of 120 coding tasks. The default setup passed it too: +0.55% reading, +0.26% writing, +0.30% with 8 requests at once,
no new malformed tool calls, five of five and 120 of 120.

**Not tested on a ring.** `DIRECT_PROMPT=0`, `TRIM_EXTRA=0` and `ROCE_GATHER=0` switch the changes off one by one. With `DIRECT_PROMPT=0`, also set `SHORT_PROMPT_ROWS=240`.

## What `s21` adds

**Reading a long prompt is shared out** (`0134`). Between the layers, every Spark used to do the same work on every token of the prompt: norms, choosing the
experts, making the experts' input smaller. Now each Spark does a quarter of the tokens and they exchange the results. This starts at 512 tokens in a step.
The idea is vLLM's sequence-parallel residual, which needs kernels that a DGX Spark does not have; ours uses ordinary collectives.

**The experts start early** (`0135`). A layer's experts used to wait until the Sparks had added up the result of the attention part. They now start beside that
network step.

**A rare wrong token is fixed** (`0136`, vLLM's [74688](https://github.com/vllm-project/vllm/pull/74688)). When a drafted token was rejected and rounding
left nothing to choose from, the replacement could be a token that the model would never pick. vLLM's own test: 12 of 32 cases fail without it, none with it.

| Tokens a second | `s20`, default | `s21`, default | `s20`, with codes | `s21`, with codes |
|---|---|---|---|---|
| 1 user | 71.0 | **72.8** | 79.9 | **82.5** |
| 4 users, total | 161 | **168** | 169 | **173** |
| 16 users, total | 282 | **287** | 292 | **298** |
| Reading a 46K prompt | 3,060 | **3,360** | 3,070 | **3,370** |
| Reading a 120K prompt (one run) | 2,520 | **2,760** | 2,540 | **2,760** |

Both versions one after the other on freshly restarted Sparks, through a 200G switch. Writing: the middle of six runs, three at temperature 0 and three at 1; the
46K prompt: three runs. The gains for 4 and 16 users are about as large as the differences between runs, so do not count on them.

With the codes, `s21` passed the full accuracy check: +0.55% reading, +0.29% writing, also with 8 requests at once, no new malformed tool calls, five of five
facts found at 30K and 120K, and 120 of 120 coding tasks. Eight short prompts gave the same tokens
and scores as an engine without the two speed changes.

**Not tested on a ring.** Both speed changes move data between all four Sparks in new ways, and we only ran them through a switch. `SHARE_ROWS=0` and
`EXPERTS_EARLY=0` switch them off.

## What `s20` adds

**Follow-up turns start sooner** (`0132`). Before reading a prompt, the engine turned the weights of all 512 experts in a layer back into the
form its prompt kernel needs. A short prompt uses only some of them, so now only those are done, and prompts of up to 240 tokens skip the step.

| New tokens in the turn, on top of about 10,000 cached | First token before | `s20` |
|---|---|---|
| 40 | 0.45 s | **0.23 s** |
| 120 | 0.49 s | **0.30 s** |
| 250 | 0.55 s | **0.43 s** |
| 460 | 0.62 s | **0.51 s** |
| 900 | 0.70 s | **0.62 s** |
| 1,800 | 0.91 s | **0.83 s** |

Real code and prose, one user, with our codes; "before" is the same engine with both changes switched off. Longer prompts gain about 3%. Rebuilding only the experts in use
gives the same scores to the last bit, also with junk written into the skipped ones. The route for up to 240 tokens uses another kernel, so it rounds
slightly differently. `USED_ONLY=0` and `SHORT_PROMPT_ROWS=0` switch them off.

**Writing is repeatable** (`0133`). Parts of the writing kernels in `humming` added numbers up in the order in which their workers finished, so
rounding differed from run to run. They now use a fixed order, at no speed cost that we could measure. Of 12 long replies at temperature 0, 12 came out
identical when asked again, also after heavy use; on `s19.1` it was 6. This holds for one request at a time: with others running
alongside, steps have other sizes and round differently.

**Loading new weights into a running server is refused.** It would have mixed old and new weights without a warning. Restart the server instead.

## What `s19` fixes

**Rebuild to `s19.1` or later if you use tool calls or a fixed output format.** Two separate faults are fixed:

- **Wrong characters inside tool calls** (fixed in `s12.1`, patch `0124`). A bug in `llguidance` before 1.10.0
  ([#389](https://github.com/guidance-ai/llguidance/issues/389)): after vLLM undid a rejected draft token, the next token could
  be held to the rules of the undone position. `s12` and most likely every older version are affected.
- **Tool calls that never end, or end as garbage** (fixed in `s19`, patches `0129` and `0130`). The model itself, at full precision
  too, sometimes writes `\"],` where `"],` should close a string. The string then stays open, and the model fills it with blanks or
  repeats itself. `s19` rules out the escaped form inside JSON strings when the plain form is a real candidate (at least 1% of
  its odds), and stops long runs of blanks. One request that set this off, repeated 300 times: 9 replies never ended on `s15`;
  with `0129` alone 8 never ended and 21 were garbled; on `s19` all 300 were clean.

Plain chat without tools was not affected by either. The build line is in [image/opt](image/opt/README.md).

**Also new in `s19`:** the same prompt now gives bit-identical scores on every read (`0127`, `0128`, `0131`).
Requests that do not set `min_p` now get
Mistral's recommended 0.005 (`MIN_P=0` switches it off).

**What the fixes in `s19` cost.** `s13` and `s19` one after the other on freshly restarted Sparks, both with the default 6-bit copies: 73.5 against
72.0 tok/s for one user, 154 against 155 for four, 288 against 283 for sixteen, and 3,102 against 2,986 tok/s reading a 46K prompt.
Before that restart, after days of loading models, the same `s13` image ran at only 70.5 tok/s for one user. If your speeds have
drifted down, restart the Sparks. `s19.1` corrects a mistake in `0130` and runs at the same speed. File edits were not timed again after `s13`.

## Accuracy

Perplexity is compared with Mistral's weights at full precision, on the reading path and on the writing path, each with a 95% interval
inside +1%. Tool calling (128 of 130 cases against 128 on `s8`) and coding (119 to 120 of 120 tasks, run in a sandbox) show no significant
change. Retrieval of five facts is 5 of 5 from 8K to 1M tokens (`s12`, `s13`, `s19`, `s20`, `s21` and `s22`: at 30K and 120K; `s23`: at 120K; `s25`: at 30K and 120K).

The gate scores replies the model wrote itself. Text written by people was scored separately: 592 files, about 613,000 tokens, against the same reference as the gate.

| Loss on human-written files, `s22` without codes | As plain text | Inside a user's chat message |
|---|---|---|
| Python | 0.26% | 6.6% |
| C | 0.40% | 10.0% |
| English manuals | 0.51% | 9.6% |
| Eight other languages | 0.45% | 14.4% |
| **All** | **0.40%** (0.35 to 0.45) | **9.9%** (9.2 to 10.5) |

The right-hand column is a real cost of the lower precision, and `s21` has it too (9.8%). It measures how well the model guesses what a *user* will type,
which it does badly even at full precision (perplexity 34, against 1.7 for the same files as plain text) and never has to do in use. Replies are what the gate scores.
We have not seen it affect coding, tool calls or retrieval, but it is not ruled out for other uses.

Every lossy step is scored by the accuracy gate in `tools/gate` before it is kept. Settings
that failed it, or gained nothing, are written up too: 4-bit dense layers, 8-bit expert
activations, a shared output head and a third draft token. See
[zero-skipping experts](docs/research/2026-12-27-zero-skipping.md),
[6-bit decode copies](docs/research/2026-12-27-integer-decode-copies.md),
[s8 optimizations](docs/research/2026-12-21-s8-optimizations.md),
[sharding and 4-bit](docs/research/2026-12-20-sharding-and-4bit.md),
[the first gated queue](docs/research/2026-12-19-first-gated-queue.md),
[speed patches](docs/research/2026-12-19-speed-patches.md),
[long context and repeatability](docs/research/2026-12-19-context-and-repeatability.md),
[ring qualification](docs/research/2026-12-18-ring-qualification.md) and a
[Hyperflare comparison](docs/research/2026-12-20-hyperflare-benchmark.md).

Mistral's reference engine, a vLLM fork, supports datacenter Blackwell (SM100/SM103) and Hopper
(SM90). A DGX Spark's GB10 is SM121 and is not on that list. This repo is the work to close
that gap and to run the model tensor-parallel across four Sparks cabled in a ring.

## What each step added

Total output tokens per second. Each gain is for one user, against the row above it. From "GPTQ copies instead" on, every row uses [our codes](#what-are-our-codes),
so compare those rows with each other and not with the tables above. Steps before the switch ran with a 2,200 MHz limit on the GPU clock, for cooling.
The first row is the original measurement, before the host update.

| Step | 1 user | Gain | 4 users | 16 users | Prefill at 120K | Perplexity change |
|---|---|---|---|---|---|---|
| Mistral's weights as shipped, 3 draft tokens | 25.0 | | 73.6 | 181 | | reference |
| Quantised draft head | 28.2 | +13% | 75.7 | 191 | | none |
| RDMA all-reduce, small-matrix kernel, 2 draft tokens instead of 3 | 32.1 | +14% | 90.2 | 207 | 2,123 | not lossy |
| Fused linear-attention kernel for decoding | 33.2 | +3% | 92.8 | 211 | 2,126 | −0.01% / +0.07% |
| Trunk in MXFP8 | 38.6 | +16% | 99.6 | 217 | 2,184 | +0.22% / +0.23% |
| Linear attention in MXFP8 | 46.3 | +20% | 109 | 231 | 2,274 | +0.41% / +0.25% |
| Host update: kernel, driver and firmware | 48.3 | +4% | 114 | 239 | 2,292 | same |
| Latent projections in MXFP8 | 49.8 | +3% | 116 | 240 | 2,325 | +0.49% / +0.29% |
| Latent up-projection split across the Sparks (`s7`) | 51.5 | +3% | 119 | 242 | 2,319 | +0.46% / +0.27% |
| `b12x` expert and linear-attention prefill kernels, BF12 `lm_head` | 51.2 | 0% | 121 | 245 | 2,689 | |
| 16K prefill chunks, larger KV cache | 50.9 | 0% | 122 | 249 | 2,747 | |
| `block` / `probabilistic` drafting | 51.7 | +2% | 122 | 244 | 2,746 | |
| 2-bit draft head, shared experts overlapped (`s8`) | 53.6 | +4% | 122 | 248 | 2,753 | +0.49% / +0.25% |
| 200G switch instead of the ring, GPU clock cap removed | 54 to 56 | about +3% | 116 to 129 | 237 to 247 | 2,826 | |
| Two-stage `lm_head` | 57 to 59 | about +4% | 122 to 135 | 237 to 241 | | +0.49% / +0.22% |
| 6-bit copies of the dense layers, for steps of up to 8 rows | 65 to 66 | about +13% | 126 to 130 | 237 to 238 | | +0.48% / +0.25% |
| The same copies for steps of up to 48 rows (`s10`) | 66 | 0% | 130 to 139 | 249 to 255 | 2,827 | +0.48% / +0.27% |
| GPTQ copies instead: 5 bits, 4 for the linear-attention input | 71 to 73 | about +9% | 142 to 147 | 251 to 260 | 2,840 | not run / +0.26% |
| Zero-skipping in the experts' second matrix | 82 to 83 | about +15% | 151 to 157 | 223 to 231 | 2,658 | not run / +0.36% |
| Prompts read in one pass, FP32 sums (`s11`) | 79 to 84 | 0% | 146 to 160 | 225 to 228 | 2,646 to 2,719 | not run / +0.33% |
| One read for each expert that several rows share (`s12` with the codes) | 80 to 84 | about +1% | 157 to 165 | 279 to 299 | 2,677 to 2,707 | +0.50% / +0.32% |
| Drafts copied from the conversation (`s13` with the codes) | 82; file edits 120 to 303 | 0%; file edits up to 2.8 times | 160 to 167 | 277 to 286 | 2,683 | +0.53% / +0.35% |
| Only the experts in use, fixed adding order (`s20` with the codes) | 78 to 79; first token of short turns up to twice as fast | not faster | 165 to 167 | 280 to 292 | | +0.55% / +0.27% (8 requests at once) |
| Long prompts shared out, experts start early (`s21` with the codes) | 82 to 83 | about +3% | 167 to 180 | 285 to 308 | 2,758 | +0.55% / +0.29% |
| Prompts read the experts directly, trimmed copies, scores over RoCE (`s22` with the codes) | 84 to 85 | about +3% | 175 to 189 | 300 to 316 | 2,854 | +0.55% / +0.30% |
| Sparse attention by rows, one kernel for the experts (`s23` with the codes) | 86 to 87 | about +2% | 185 to 197 | 345 to 358 | 3,787 | +0.56% / +0.31% |

Reading prompts in one pass is for follow-up turns: the first
token after 1,500 new tokens comes in 0.95 s instead of 1.28 s. Perplexity changes are on the prefill path, then the decode path,
against the weights as shipped; blank means that step was not scored on its own.

- Gains depend on the order: the same change would add a different amount somewhere else in the list.
- Rows measured on different days can differ by a few percent, so treat steps of 3% or less as small rather than exact.
- `block` / `probabilistic` drafting matters most at temperature 1, where one user went from 46.9 to 52.5 tok/s.
- The GPU clock was capped at 2,200 MHz for every row above the switch.

**Correction, 2026-12-27:** for a few hours the `s11` rows here gave prefill-path figures (+0.34 to +0.37%) that were
decode-path scores with one request at a time. The prefill path had not been scored for `s11`; the `s12` figures above are from that test.

**Tried and left out**

| Change | Result |
|---|---|
| Linear attention in 4-bit MXFP4, prompts included | Failed the accuracy check: +2.00% / +0.97%. The GPTQ codes use 4 bits only for its input projection, only while decoding, and with GPTQ |
| All decode copies in 4-bit GPTQ | Failed: +1.38% |
| Everything in 4-bit MXFP4 | 61.5 tok/s at the time, but +3.28% / +1.86% |
| Latent projections in 4-bit | Within the limit, but no faster |
| 3 or 4 draft tokens on `s10` | 62 to 66 and 59 to 63 tok/s, against 65 to 67 with 2 |
| Whole-graph capture, compile mode 3 | No gain |
| 24K prefill chunks | Slower (2,510 tok/s), and ran out of memory |

Details are in the [research notes](docs/research/).

## Start here

- [Engine survey](docs/research/2026-12-18-engine-survey.md): what the model is, what the
  reference engine does on a GB10, the routes considered and why.
- [Design](docs/specs/2026-12-18-design.md): the staged plan.

## Copied drafts

When one request runs alone and its last 16 tokens have appeared earlier in the conversation, `s13` and later copy the next 24 tokens from
there and checks them all in one step. Otherwise it drafts 2 tokens with the MTP head as before. Every copied token is
verified like any other draft, and only the request's own conversation is searched.

| One user, thinking off, with the GPTQ codes | `s12` | `s13` |
|---|---|---|
| One change in a 300-line file, whole file returned | 107 to 110 | 297 to 303 |
| Rename in a 120-line file | 104 to 108 | 181 to 192 |
| Add type hints to 150 lines | 96 to 101 | 120 to 148 |
| Write a diff | 90 to 97 | 88 to 93 |
| New code | 90 to 97 | 83 to 95 |

Tokens a second; `s12` at temperature 0, `s13` at 0 and 1. With the default 6-bit copies the same edits run at 218 to 285, 182 to 184 and 90 to 137. New code and diffs can be a few percent slower, because some copies are wrong.
Requests that force a format (JSON schema, grammar) and steps with several requests do not copy. `COPY_DRAFTS=0 deploy/serve-fast.sh start` switches
it off. [How it was tested](docs/research/2026-12-27-copied-drafts.md).

## Using a switch

The scripts start in ring mode, for four Sparks cabled to each other with no switch: each Spark
talks to its two neighbours only. With a switch every Spark reaches every other, so use the direct
mode. Give the devices and the address index of your own switch ports:

```bash
export EXTRA_ENV="-e VLLM_ALLREDUCE_B12X_ROCE_RING=0 -e NCCL_IB_SUBNET_AWARE_ROUTING=0 \
  -e NCCL_IB_HCA==rocep1s0f1,roceP2p1s0f1 -e B12X_ROCE_HCA=rocep1s0f1,roceP2p1s0f1 \
  -e NCCL_IB_GID_INDEX=3 -e B12X_ROCE_GID_INDEX=3"
deploy/serve-fast.sh start
```

- The devices are the two RoCE devices of the port that goes to the switch (`ibv_devices`).
- The index is that port's RoCE v2 entry for its IPv4 address (`show_gids`). It must be the same
  on all four Sparks.
- If the switch gives RDMA traffic its own lossless class, also set `NCCL_IB_TC` and
  `B12X_ROCE_TRAFFIC_CLASS` to the value it expects.

Image tags were called `ring-s7`, `ring-s8` and so on before 2026-12-27. They are now `s7`, `s8`,
`s10` and so on, and the base image is `spark-m5f:base`: every one of them runs on a ring or a switch.

## Layout

- `docs/research/`: findings, each claim marked with its source.
- `docs/specs/`: designs.
- `image/`: the serving image (official vLLM nightly, compatibility patches, rebuilt NCCL);
  `image/opt/` holds the optional speed patches, each measured separately.
- `deploy/`: ring test, start / stop / status, cooling; a site file describes the cabling.
- `tools/gate/`: the accuracy gate. Perplexity against a reference on the prefill and decode
  paths with bootstrap intervals, 130 tool-call cases and 120 coding tasks. All prompts and
  tasks were written for this repo.
- `tools/probe_collectives.py`: weight-free test of the ring.
- `tools/needle.py`: long-context retrieval check.
- `tools/tensor_inventory.py`: lists a checkpoint's tensors from its safetensors headers,
  without downloading the weights.
- `data/`: the model's `params.json` and tensor inventory at the pinned revision.

## Why it was hard to run

- The model fits easily: 240.5 GiB, about 60 GiB per Spark at tensor-parallel 4.
- The reference engine fails on a GB10 at one point, the choice of expert kernel. The kernel
  it uses on Hopper already has an SM120+ path.
- Speed at low concurrency is set by the BF16 trunk, which is 10% of the file but 79% of the
  bytes read per token.

## Credits and licence

Apache-2.0 (`LICENSE`). This repo holds no weights; the model, and the codes on Hugging Face, are under Mistral's licence.

It stands on other people's work, listed in `NOTICE`: the four-Spark vLLM recipe by
`willyb23`, patches from `ericlewis/spark-nemochonk`, which also had separate writing weights before us, the NCCL ring patches from
`christopherowen/spark-ds41f`, the b12x kernels from `local-inference-lab/flashinfer`, and
pull requests to vLLM and to Mistral's fork. What is ours: the ring and repeatability fixes
(0101 to 0103), the latent-projection patches (0106, 0107), two fixes for 4-bit dense layers
(0108, 0109), the two-stage head and the integer decode copies (0117, 0118), given codes, zero-skipping, in-pass state and shared expert reads (0119 to 0122), copied drafts (0123), the tool call fixes (0124, 0129, 0130), repeatable prompt reads (0127, 0128, 0131), rebuilding only the experts in use (0132), the fixed adding order for `humming` (0133), the accuracy gate and the measurements.
