# Accuracy gate

Tools for deciding whether a lossy speed setting (quantisation, a different kernel) is close
enough to the full-precision reference configuration. Standard library only, Python 3.10+.
Every tool that talks to the endpoint takes `<base url> <api key file>` like
`tools/needle.py`. The key is read at run time and is never printed or written to an output
file. Outputs are JSONL, one record per prompt or case, written as each one finishes. If a
run is interrupted, run the same command again and it carries on.

## Pass rule

A setting passes when all three hold against the reference configuration:

1. **Perplexity rises by at most 1%.** This is judged on the upper end of the 95% interval
   from `compare.py`.
2. **At most 1 point is lost on the coding tasks.** With 120 tasks, 1 point is 1.2 tasks, so
   the rule allows at most one task lost, net.
3. **No new malformed tool calls** in `toolcalls.py --compare`.

## What each tool measures

| File | Measures | Samples |
|---|---|---|
| `prompts.jsonl` (built by `make_prompts.py`) | Prompt set for the perplexity check | 400 prompts: code 80 (15 languages, bug-finding, explanations), tools 50 (with tool schemas), json 50, maths 70, prose 55, summarise 55, multilingual 40 (24 languages) |
| `capture.py` | Log-probabilities of the reference continuation, scored with the configuration's own weights, plus the top 20 alternatives at each position | Up to 256 generated positions per prompt, so about 100,000 in all |
| `compare.py` | NLL change, perplexity change, top-1 agreement and KL, per category and overall, with a bootstrap interval that resamples prompts | Same |
| `toolcases.py` + `toolcalls.py` | Whether tool calls parse, pick the right function, satisfy the schema and carry the right key values | 130 cases: single 30, choice 30, parallel 20, none 20, nested 15, enum 15 |
| `coding_tasks.py` + `coding.py` | Python tasks checked with hidden assert tests, run in a sandbox | 120 tasks. All 120 reference solutions pass in the docker sandbox and in bwrap, and a do-nothing answer fails all 120 (`coding.py --validate`) |
| `selftest.py` | Runs the tools end to end against a local mock endpoint | n/a |

### Perplexity (`capture.py`, `compare.py`)

The capture builds on `tools/logprob_capture.py` and uses the same scoring call. It sends
`/v1/completions` the whole token sequence as the prompt, with `max_tokens: 1` and
`prompt_logprobs: 20`. The engine scores every position of the given sequence and does not
sample.

- **Reference mode** runs in three steps:
  1. `/tokenize` renders the server's own chat template from the prompt's `messages` and
     `tools`.
  2. `/v1/completions` continues those token ids greedily (temperature 0, 256 tokens) with
     `return_tokens_as_token_ids`.
  3. The scoring call above scores prompt plus continuation.
- **Candidate mode** (`--candidate ref.jsonl`) runs the scoring call only, on the reference's
  token ids.

Both files therefore hold the same measurement of the same ids, and `compare.py` checks the
ids position by position. Generation-time log-probabilities are not used, because they come
from a different code path.

The prompt text is scored in the same call. `compare.py` reports it on a separate line, and
it does not count towards the verdict.

KL is taken over the reference's top 20 plus one bucket for the rest of the vocabulary. A
token missing from the candidate's top 20 is given the candidate's 20th log-probability, so
the figure is an approximate lower bound on the true KL.

Exit codes: 0 pass, 1 fail, 2 inconclusive (the interval straddles the threshold, or prompts
are missing).

### Tool calls (`toolcalls.py`)

Each case goes to `/v1/chat/completions` with its `tools`, at temperature 0, so it goes
through the server's template and its mistral tool parser. Each reply lands in one of three
classes:

- **malformed**: one of these:
  - the arguments are not a JSON object;
  - the call names a function that was not offered;
  - the arguments break the schema (a required argument missing, a wrong type, a value
    outside the enum, or an argument the schema forbids);
  - tool-call markup is left unparsed in the text.
- **fail**: well formed but wrong: the wrong function, the wrong number of calls, a wrong
  value in a checked argument, a call where none was needed, or no call where one was.
- **pass**: none of the above.

The run lists every malformed reply verbatim. `--compare` prints newly failing and newly
passing cases, the net change, an exact McNemar p-value, and every new malformed reply. It
exits 1 when there is at least one new malformed reply.

Checked values are only things the user states literally, such as cities, ids, counts and
enum values. Strings are compared casefolded, numbers numerically and lists in any order.

### Coding (`coding.py`)

Collection asks for one ```` ```python ```` block and keeps the last one in the reply.
Collection never runs code.

Running needs `--sandbox` and refuses without it. Both sandboxes are available on the
machine that built this:

- **docker** (preferred). The command is `docker run --rm -i --pull never --network none
  --read-only --tmpfs /tmp --memory 512m --cpus 1 --pids-limit 64 --user 65534:65534
  --cap-drop ALL --security-opt no-new-privileges python:3.12-slim python3 -I -`. The program
  arrives on stdin and nothing is mounted. The limit is 20 s per task. The image must already
  be present, because it is never pulled.
- **bwrap**. The program runs under `--unshare-all` with read-only /usr, a tmpfs /tmp, and no
  /home or /etc, with address-space, CPU and file-size limits. bwrap has no process-count
  limit.

`--compare` gives the paired pass and fail changes, the net change in points, and an exact
McNemar p-value. It exits 1 when more than `--max-points-lost` points are lost (default 1).

## Commands

`URL` is the endpoint, for example `http://<host>:<port>`, and `KEY` is the key file. Run
these from `tools/gate/`.

### Reference configuration (once)

```sh
python3 capture.py   $URL $KEY ref.jsonl --parallel 4 --label ring-det
python3 capture.py   $URL $KEY ref-rescore.jsonl --candidate ref.jsonl --parallel 4   # noise floor
python3 compare.py   ref.jsonl ref-rescore.jsonl            # must be exactly 0: top-1 100%, NLL +0.00000
python3 toolcalls.py $URL $KEY tools-ref.jsonl --label ring-det
python3 coding.py    $URL $KEY code-ref.jsonl --label ring-det
python3 coding.py    --run code-ref.jsonl code-ref-res.jsonl --sandbox docker
```

Repeatable mode (`VLLM_HUMMING_BATCH_INVARIANT=1`) was only shown to be bit-exact one request
at a time. If the re-score above is not exactly 0 at `--parallel 4`, batching changes the
numbers:

1. Re-score the reference at `--parallel 1`.
2. Use that file as the first argument to `compare.py`.
3. Score every candidate at `--parallel 1` too.

Running the tool-call and coding collection twice on the reference shows how many cases flip
from run-to-run noise alone.

### Each candidate setting

```sh
python3 capture.py   $URL $KEY cand.jsonl --candidate ref.jsonl --parallel 4 --label ring-opt1
python3 compare.py   ref.jsonl cand.jsonl --json cand-ppl.json          # exit 0 / 1 / 2
python3 toolcalls.py $URL $KEY tools-cand.jsonl --label ring-opt1
python3 toolcalls.py --compare tools-ref.jsonl tools-cand.jsonl          # exit 0 / 1
python3 coding.py    $URL $KEY code-cand.jsonl --label ring-opt1
python3 coding.py    --run code-cand.jsonl code-cand-res.jsonl --sandbox docker
python3 coding.py    --compare code-ref-res.jsonl code-cand-res.jsonl    # exit 0 / 1
```

Try `--limit 3` first against a new server. The capture depends on four things this repo has
not yet checked against the real endpoint:

- `/tokenize` with `messages` and `tools` under `--tokenizer-mode mistral`;
- token-id prompts on `/v1/completions`;
- `return_tokens_as_token_ids`;
- `prompt_logprobs` keyed by token id. The existing baseline files show this one works.

If `/tokenize` rejects `tools`, only the 50 `tools` prompts fail, each with its error.
`--tokenize-extra '{"...": ...}'` passes extra fields to `/tokenize`.

## How long it takes

These times are estimated from the measured speeds in `docs/research/2026-12-19-speed-patches.md`
(repeatable mode: 25 tok/s for one user, 74 for four, 181 for sixteen; prefill about
2,000 tok/s). They have not been timed on the endpoint.

| Run | Work | `--parallel 4` | `--parallel 16` | `--parallel 1` |
|---|---|---|---|---|
| Reference capture | 400 × 256 generated tokens, plus scoring | about 25 min | about 10 min | about 70 min |
| Candidate capture | 400 scoring calls of about 300 to 800 tokens, no generation | about 5 min | about 5 min | about 5 to 10 min |
| Tool calls | 130 replies, assuming about 300 tokens each including reasoning | about 9 min | about 4 min | about 26 min |
| Coding, collection | 120 replies, assuming about 1,000 tokens each including reasoning | about 27 min | about 11 min | about 80 min |
| Coding, sandbox run | 120 containers | under 1 min | | |

The model always reasons, so most of the 256 positions scored per prompt are reasoning text.
That is still the model's own output, but per-category numbers describe reasoning about code
or maths more than the final code or answer.

## What the sample sizes can resolve

### Perplexity: about ±0.1 to 0.2% at 95%

At the threshold, a 1% perplexity rise is 0.00995 nats per token.

**Assumptions:**

- For a small change, the per-token NLL difference has a standard deviation of about
  √(2·KL). The lossy settings measured so far have KL 0.003 to 0.005, which gives about 0.08
  to 0.10 nats.
- There are about 100,000 positions.
- Positions within one prompt are correlated, so allow a design effect of up to 4.

**Arithmetic:** the standard error is about 0.1 / √100,000 × 2 ≈ 0.0006 nats. That puts the
95% interval at about ±0.0012 nats, or ±0.12% in perplexity.

**What that means:**

- A setting whose true rise is below about 0.85% passes.
- A setting above about 1.15% fails.
- In between, the result is inconclusive. The MXFP8 trunk plus linear attention, measured at
  +0.9% on 796 positions, is likely to land in that band.
- `compare.py` prints the real interval, which replaces this estimate.
- The interval covers the sampling of prompts. It does not cover run-to-run engine noise,
  which the re-score check above measures (zero in repeatable mode).

### Tool calls: misses a malformed rate below about 2%

With 130 cases, a candidate whose replies become malformed at rate p shows at least one new
malformed reply with probability 1 − (1 − p)^130:

| p | Chance of catching it |
|---|---|
| 0.5% | 48% |
| 1% | 73% |
| 2.3% | 95% |

Zero malformed replies out of 130 bounds the rate below 2.3% at 95% confidence (the rule of
three).

For pass rate, the net change has a standard error of about √D / 130, where D is the number
of discordant cases.

When the engine is not bit-repeatable, a single new malformed reply can come from noise. Re-run
those cases before rejecting a setting on one reply.

### Coding: cannot resolve 1 point; catches losses of 5 to 8 points or more

The 95% interval on the net change is about ±1.96·√D / 120 × 100 points, where D is the
number of tasks that flip in either direction:

| D | 95% interval |
|---|---|
| 4 | ±3.3 points |
| 10 | ±5.2 points |
| 20 | ±7.3 points |

Even with every flip going the same way, the exact McNemar test needs 6 flips to reach
p < 0.05 (p = 0.031), and 6 tasks is 5 points.

To resolve a 1-point loss with 80% power at 5% discordance would take about 4,000 tasks.

The "at most 1 point" rule is therefore a point estimate on noisy data. A setting that does
not change quality at all, but flips 10 tasks at random, loses 2 or more tasks net 38% of the
time, and so fails the rule by chance. Read a coding failure together with its McNemar p:

- p ≥ 0.05 with a loss of 2 to 5 tasks is not evidence of harm.
- A loss of 6 or more tasks, or p < 0.05, is.

The perplexity check carries the fine resolution. The other two checks are tripwires for
gross breakage.

## Self-test

```sh
python3 selftest.py            # about 10 s; add --no-coding to skip the docker part
```

It starts three mocks of the endpoint on 127.0.0.1: one clean, one slightly perturbed and one
strongly perturbed. Against them it checks that:

- the capture resumes cleanly after an interrupted run, including a torn last line;
- `compare.py` passes the clean and the slightly perturbed candidates, fails the strongly
  perturbed one, and returns inconclusive when the threshold sits inside the interval;
- `toolcalls.py --compare` passes clean and fails perturbed (28 new malformed replies);
- `coding.py` refuses to run without `--sandbox`, and on 24 tasks in docker passes clean and
  fails perturbed;
- the key appears in no output file.

## Changing the sets

- Edit `make_prompts.py` and run it to rewrite `prompts.jsonl`.
- `capture.py` records the prompt file's hash, and `compare.py` will not compare captures from
  different sets.
- After changing `coding_tasks.py`, run `python3 coding.py --validate --sandbox docker`.
- All prompt, case and task text was written for this repo. None of it comes from a
  published benchmark.
