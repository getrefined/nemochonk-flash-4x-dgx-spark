# First gated queue: six settings on image `ring-s3`

2026-12-19. Six settings run back to back on one image, three of them through the full
accuracy gate (`tools/gate`). Host software during the run: kernel 7.0.0-1019, driver
580.178.04.

## Common settings

- Image `ring-s3`: patches 0102 0004 0005 0008 0009 0010 0013 0011 0103 0104 0105 0201 0202 0204.
- Two draft tokens, quantised draft head, repeatable expert kernel, ring RDMA all-reduce.
- 0104 (fused linear-attention decode) is on in every row below.
- Reference for the gate: image `ring-det`, three draft tokens, repeatable expert kernel,
  everything at full precision. Scoring is serial (one request at a time).
- The 1% rule: perplexity may rise by at most 1% against the reference, on the prefill
  path and on the decode path; no new malformed tool calls. Coding tasks and tool cases
  act as alarms.

## Speed

Tokens a second at 1, 4 and 16 users; prefill at a 120K-token prompt; mean accepted draft
length.

| Setting | 1 user | 4 users | 16 users | Prefill | Accepted |
|---|---|---|---|---|---|
| Before 0104 (`ring-fast`, for scale) | 32.0 | 89.6 | 207.7 | 2,123 | 2.12 |
| 0104 only | 33.2 | 92.8 | 210.6 | 2,126 | 2.16 |
| + 0201 activation kernel | 33.1 | 92.7 | 209.2 | 2,123 | 2.22 |
| + whole-graph capture and compile mode 3 | 33.9 | 92.7 | 208.4 | 2,128 | 2.19 |
| + 0204 warm-up and 0202 grammar skip | 33.3 | 92.0 | 210.9 | 2,126 | 2.18 |
| + 8-bit trunk (0008) | 38.6 | 99.6 | 216.9 | 2,184 | 2.17 |
| + 8-bit trunk and 8-bit linear attention (0008, 0010) | 46.3 | 109.0 | 230.9 | 2,274 | 2.25 |

Every setting found 5 of 5 facts in the 120K retrieval prompt.

## Accuracy

Perplexity change against the reference with its 95% interval. The limit is +1.00%.

| Setting | Prefill path | Decode path | Tool cases | Malformed | Coding |
|---|---|---|---|---|---|
| 0104 only | −0.014% [−0.040, +0.012] | +0.071% [+0.036, +0.104] | 128 of 130 (reference 128) | 0 | 120 of 120 |
| + 8-bit trunk | +0.217% [+0.173, +0.263] | +0.228% [+0.172, +0.286] | 128 of 130 | 0 | 120 of 120 |
| + 8-bit trunk and linear attention | +0.412% [+0.357, +0.466] | +0.254% [+0.188, +0.317] | 128 of 130 | 0 | 120 of 120 |

All three pass. The three quick settings (0201, graph settings, warm-up) were not gated.

## Reading

- **The two 8-bit steps are the first large gain.** One user goes from 33.2 to 46.3 tokens
  a second (+39% on top of 0104, +45% against `ring-fast`), sixteen users from 210.6 to
  230.9 (+10%), prefill from 2,126 to 2,274 (+7%). The cost is 0.4% of perplexity on the
  prefill path and 0.25% on the decode path, inside the 1% rule with room left.
- **Linear attention at 8 bits gains more than the trunk at 8 bits** for one user (+7.7
  against +5.4 tokens a second), although its weights are the smaller share. Its decode
  work is many small matrix products per layer, which is where reading fewer bytes helps
  most.
- **0104 costs nothing measurable.** Its prefill-path interval spans zero and its
  decode-path change is 0.07%.
- **The ported activation kernel (0201) gains nothing here.** Its output is identical to
  the run without it, as the port intended, so it is safe but pointless on this stack.
- **Whole-graph capture with compile mode 3 gave +2% for one user only**, and it changes
  the numbers (the scoring capture differs). It needs a repeat and a gate run before it is
  worth keeping.
- **The warm-up and grammar skip change no steady-state speed**, which is expected: the
  warm-up moves a one-off compile to start-up, and the benchmark prompts already avoid the
  grammar.

## A correction to "batched scoring is defective"

The gate's first run found that scoring 16 requests at once disagrees with scoring one at a
time by far more than rounding: on prompt text, top-1 agreement 89.6%, KL 0.053, largest
difference 10.6 nats. That was recorded as a possible defect in batched prefill.

This queue weakens that reading. Serial scoring on `ring-s3` against serial scoring on
`ring-det`, with no batching on either side, gives the same figures: top-1 agreement
89.58%, KL 0.0526, largest difference 11.3 nats on prompt text, and KL 0.0015 on the
continuation in both cases.

Two unrelated small perturbations giving the same size of change suggests a fixed-size
response to any perturbation, which is what a discrete choice flipping would look like
(which blocks sparse attention selects, or which experts the router picks). It is not yet
tested directly. The planned test stands: one prompt alone, the same prompt in parallel
copies, and the same prompt while another request decodes.

It also means the gate's noise floor is set by the model, not the engine: about KL 0.0015
on the continuation for any change at all. The perplexity verdict is unaffected, because
these flips average out (the 0104 interval spans zero).

## Not yet done

- 8-bit expert activations (`--quantization-config '{"moe":{"activation":"mxfp8"}}'`).
- The 0104 tile sweep at sixteen users.
- A repeat of the best setting after the host update, to separate the update's effect.
