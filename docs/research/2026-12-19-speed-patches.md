# Speed patches, one at a time

2026-12-19, four DGX Sparks in a ring, 3-token draft model, 1M context limit, repeatable mode
on (`VLLM_HUMMING_BATCH_INVARIANT=1`, see `2026-12-19-context-and-repeatability.md`), so every
row is compared with the reference exactly. Speed is `speed.py` at 600 tokens per request;
scores are `tools/logprob_compare.py` against `data/baseline/2026-12-19-repeatable.json` over
796 positions; retrieval is `tools/needle.py` at 120K tokens.

| Setting | Image | 1 user, tok/s | 4 users | 16 users | Top-1 agreement | NLL change, nats/token | KL (top 20) | Retrieval |
|---|---|---|---|---|---|---|---|---|
| Reference | `ring-det` | 25.0 | 73.6 | 181.0 | 100% | 0 | 0 | 5 of 5 |
| + quantised draft head (`MTP_HEAD=nvfp4`) | `ring-dh` | 28.2 | 75.7 | 190.9 | 100.00% | 0.00000 | 0.000000 | 5 of 5 |
| + MXFP8 trunk (`VLLM_ML5_TRUNK=mxfp8`) | `ring-opt1` | 32.0 | 83.7 | 186.6 | 97.61% | +0.00485 | 0.003158 | 5 of 5 |

- **Draft head: free.** It changes what the drafter proposes, never what the model accepts,
  and the scores are identical at every position. Mean acceptance 2.38 tokens per step.
- **MXFP8 trunk: faster and measurably lossy.** One user gains 13%. Against the reference it
  changes the top choice at 2.4% of positions and costs 0.005 nats per token (about 0.5% in
  perplexity). For scale, two runs of the stock engine differ from each other at 1.5% of
  positions with no change in NLL (0.0006). Loading takes 164 s per rank instead of about 110,
  because the conversion runs on the CPU. 122 linears run on `B12xMxfp8LinearKernel` from the
  stock FlashInfer in the image. Mean acceptance 2.36.
- The published recipe reports 32 tok/s for these two steps together on a switch; the ring
  gives the same.
