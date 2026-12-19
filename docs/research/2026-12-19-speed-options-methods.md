# Speed options, method side: layouts, speculation, checkpoints, engines, the bandwidth bound

Researched 2026-12-19 for `mistralai/NemoChonk-Flash-422B-A24B-Preview` on four DGX Sparks
(GB10, tensor-parallel 4, vLLM). This note covers five things: other ways to split the model,
speculation beyond the built-in 3-token drafter, smaller published checkpoints, other engines,
and the memory-bandwidth ceiling, plus model-level methods that cut work per token. Kernels,
precision, all-reduce and prefill are in the companion notes.

Every claim is marked with where it comes from:

- **[code]** read in source at a named commit;
- **[pr]** / **[issue]** a pull request or issue, numbers self-reported by its author;
- **[card]** a model card or repository README, self-reported;
- **[paper]** a paper;
- **[forum]** a forum post, self-reported;
- **[here]** measured in this repo (`2026-12-19-speed-patches.md`);
- **[estimate]** my arithmetic, inputs shown, not measured.
- **[untested]** expected from the code, not run.

Nothing in this note was run on a GPU. Community numbers are one or two days old.

## Headline findings

1. **The step is memory-bound, and the row count sets the rest.** From this repo's own
   measurements, a decode step costs about 52 ms fixed plus about 4.9 ms per position in the
   batch. The 4.9 ms is the routed experts of one position (1.05 GB per Spark), which works out
   at 216 GB/s. **[estimate]** from **[here]**, section 1.
2. **One user without a drafter is at 54% of the 273 GB/s ceiling and about 70% of a
   realistic one.** About 37 to 40 of the 57 ms is weight reads, 7 to 10 ms is NCCL, the
   remaining 7 to 13 ms is everything else. **[estimate]**
3. **Tensor-parallel 4 is the right layout and nothing else comes close.** Pipeline, hybrid,
   data-parallel, expert-parallel and two-replica layouts all make each Spark read more bytes
   per token. On the same hardware, with a comparable model, pipeline 2 x tensor 2 measured 44
   to 52% slower than tensor-parallel 4 at every concurrency. **[card]** section 2.
4. **The unpruned model does not usefully fit two Sparks at any trunk precision.** The 4-bit
   experts alone are 100.4 GiB per Spark. **[estimate]** section 2.
5. **A third draft token costing 9.6 ms is what the bytes predict. The second costing 3.5 ms
   is the odd one.** One extra position (4.9 ms) plus one drafter pass (about 2.6 ms) is about
   7.5 ms, which is also the mean of the three measured increments. **[estimate]** section 3.
6. **There is an engine written for this exact case that the earlier survey missed.** NVIDIA's
   Hyperflare (Rust runtime, SM103/SM120/SM121) has a Mistral 5 recipe, a ring transport and a
   community package for Flash on four Sparks: 37.8 to 42.7 tok/s for one user, 107.6 at four.
   **[card]** section 5.
7. **Copying drafts from the context in front of the drafter is the largest lossless
   speculation gain with a measurement on a Spark:** +15 to 28% on edit and copy-heavy
   prompts, +3 to 4% on general ones. It is an unmerged vLLM pull request. **[pr]** section 3.
8. **At sixteen users the step reads most of the expert weights.** Batch-aware expert routing
   (published, no retraining, lossy) cuts that by a quarter to a third. **[paper]** section 6.

---

## 1. The physical bound

### Inputs

From `data/flash-tensor-groups.txt` and `data/flash-params.json`. **[here]**

| Part | Stored as | GiB | Read per decoded position |
| --- | --- | ---: | --- |
| Routed experts, 36 layers x 512 | MXFP4 with scales | 200.81 | 10 of 512 per layer: 3.922 GiB |
| Trunk: attention projections (52 layers) | BF16 | 15.02 | all |
| Trunk: shared experts (36) | BF16 | 5.41 | all |
| Trunk: dense FFN (4), latent down/up (36), output gates, routers, indexer | BF16 | 4.54 | all |
| **Trunk total** | BF16 | **24.97** | all |
| Output head | BF16 | 2.75 | all |
| Input embedding | BF16 | 2.75 | one row |
| Drafter: experts 5.58, dense 0.49 | MXFP4 / BF16 | 6.07 | per draft pass, see below |
| Vision | BF16 | 3.16 | none for text |

Of the trunk, 12.63 GiB is the linear-attention ("GDP") projections (40 of 52 attention layers
plus the output gates) and 12.34 GiB is the rest. **[estimate]**

Assumptions:

- Every weight matrix is split four ways, so each Spark reads a quarter of every byte. The
  output head is a `ParallelLMHead`, which shards by vocabulary. **[code]**
  https://github.com/vllm-project/vllm/blob/ca8a384c54e9f6dd680e9c79d8026667dd28de05/vllm/models/mistral/mistral_large5/nvidia/model.py
- The four Sparks read in parallel, so the step time is one Spark's bytes over one Spark's
  bandwidth.
- KV-cache reads, recurrent state and activations are ignored (small at short context).
- Block-scaled formats cost 8.25 bits per weight (MXFP8), 4.5 (NVFP4) and 4.25 (MXFP4).

### Bandwidth: spec and measured

| Figure | Source |
| --- | --- |
| 273 GB/s, spec | NVIDIA product page **[card]** https://www.nvidia.com/en-us/products/workstations/dgx-spark/ |
| 229 to 230 GB/s, CUDA copy and triad, 128 MB buffers, idle | user **[forum]** https://forums.developer.nvidia.com/t/the-ddr-bandwidth-is-significantly-lower-than-the-claimed-273gb-s/363238 |
| 177 written / 193 checked GB/s, Vulkan memtest | user, same thread **[forum]** |
| 161 to 166 GB/s GPU read, 164 to 167 copy, 4 GB buffer, idle; 90 GB/s read under inference load | users **[forum]** https://forums.developer.nvidia.com/t/gb10-hardware-baseline-first-direct-measurements-and-findings/367851 |
| 231 GB/s implied by decode speed (12.32 tok/s x 18.77 GB), one Spark, 4-bit dense model | blog **[forum]** https://ai-muninn.com/en/blog/dgx-spark-bandwidth-ceiling-85-percent |
| **216 GB/s implied by this cluster's own per-position cost** | **[estimate]**, next subsection |

No NVIDIA staff figure for measured bandwidth was found. The "90 GB/s under load" figure
measures a probe competing with a running model, not what the model itself gets.

### Two numbers this repo already measured

- One user, no drafter: 57.1 ms per step. Four users, no drafter: 55.8 tok/s, so 71.7 ms per
  step. **[here]** Three extra positions cost 14.6 ms, **4.87 ms each**.
- One position's experts are 3.922 GiB / 4 = 0.98 GiB = 1.053 GB per Spark. 1.053 GB in
  4.87 ms is **216 GB/s**. **[estimate]** This is an upper bound on the true cost per byte
  (each position also adds a little compute), so the Sparks deliver at least 216 GB/s to the
  expert kernel. It agrees with the 229 to 231 GB/s figures above.
- Extrapolating to zero positions gives a **fixed cost of about 52 ms** per step.

The same model reproduces the other measurements to within about 10%: **[estimate]**

| Case **[here]** | Positions | Measured step | Model: 52 + 4.87 x distinct experts / 10 |
| --- | ---: | ---: | ---: |
| 1 user, 0 drafts | 1 | 57.1 ms | 57 |
| 4 users, 0 drafts | 4 | 71.7 ms | 71 |
| 4 users, 1 draft | 8 | 87.7 ms | 88 + drafter |
| 4 users, 2 drafts | 12 | 103 ms | 105 + drafter |
| 4 users, 3 drafts | 16 | 113 ms | 120 + drafter |
| 16 users, 3 drafts (reference) | 64 | about 210 ms | 231 + drafter |

"Distinct experts" assumes uniform routing: 512 x (1 - (1 - 10/512)^M) per layer for M
positions. Real routing is skewed, so the model over-predicts at high load. The measured
step for the multi-user rows is users x tokens per step / throughput, using the one-user
tokens per step (1.68, 2.10, 2.28), which is an assumption.

### Ceiling for one user, no drafter, tensor-parallel 4

Bytes per Spark per step, and steps per second if weight reads were the only cost.
**[estimate]**

| Trunk and head precision | GB per Spark | 273 GB/s | 230 | 216 | 165 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 trunk, BF16 head (as shipped) | 8.49 | 32.1 | 27.1 | 25.4 | 19.4 |
| MXFP8 trunk and GDP, BF16 head | 5.25 | 52.0 | 43.8 | 41.2 | 31.4 |
| NVFP4 trunk and GDP, BF16 head | 3.68 | 74.3 | 62.6 | 58.8 | 44.9 |
| NVFP4 trunk and GDP, MXFP8 head | 3.32 | 82.3 | 69.3 | 65.1 | 49.7 |

- **Measured: 17.5 tok/s (57.1 ms).** That is 54% of the spec ceiling, 65% of the 230 GB/s
  ceiling and 69% of the 216 GB/s one.
- If all 57.1 ms were weight reads, the effective rate would be 149 GB/s. So the true rate is
  above 149 and, from the per-position slope, about 216.

### Where the 57 ms goes **[estimate]**

| Part | ms | How it is known |
| --- | ---: | --- |
| Weight reads, trunk and head (7.44 GB per Spark) | 32 to 35 | bytes at 216 to 230 GB/s |
| Weight reads, one position's experts | 4.9 | measured slope |
| All-reduce over NCCL, 92 to 130 per step at 79 us | 7 to 10 | count is an estimate (design note); 79 us **[here]** |
| Everything else: kernel launches, sparse-attention and linear-attention decode kernels, sampling, scheduler | 7 to 13 | remainder |

Checks against measured changes **[here]**:

- MXFP8 on the non-GDP trunk removes 1.66 GB per Spark: predicted 7.7 ms, measured about 10.
- MXFP8 on the GDP projections removes 1.70 GB: predicted 7.9 ms, measured about 5.
- The RDMA all-reduce saves 62 us per reduce: predicted 6 to 8 ms, measured 3 to 6.
- The NVFP4 draft head saves 0.53 GB per drafter pass: predicted 7.4 ms for three passes,
  measured about 10.

Two outside data points bound the "everything else" share for this architecture. On one GB300
Hyperflare reports 120 steps per second for Flash (8.3 ms for the whole step). **[card]**
https://huggingface.co/local-inference-lab/NemoChonk-Flash-422B-A24B-Preview On one B300, vLLM
with a width-pruned MXFP8 checkpoint reports 127.7 to 136.2 tok/s at about 42% acceptance with
3 drafts, about 17 ms per step with four positions. **[card]**
https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300 On one Spark, a Rust
engine with 2-bit experts decodes Flash at 17.45 tok/s without drafts (57 ms). **[card]** That
is roughly 85 to 90% of that checkpoint's own memory ceiling, assuming about 4.8 bits per trunk
weight and 2.2 per expert weight. **[estimate]**
https://huggingface.co/Baekpica/NemoChonk-Flash-422B-A24B-Preview-VQ-GGUF

### What this implies

- **Bytes are the first lever.** A 4-bit trunk takes the memory part of the step from about
  40 ms to about 17. Nothing in this note's scope is worth as much for one user.
- **After that, the fixed non-memory part (15 to 23 ms) is the limit.** With an MXFP8 trunk the
  step is about 24 ms of reads plus that. This is where all-reduce and kernel work pay.
- **Positions are expensive here.** On datacenter GPUs an extra verification row is nearly
  free. On a Spark each costs 4.9 ms, about 9% of a step. This changes which speculation
  methods pay (section 3).
- **At high load the step is expert traffic.** Sixteen users with three drafts is 64 positions,
  about 367 distinct experts per layer of 512: 38.7 GB per Spark per step against 7.4 GB for
  the trunk and head. Trunk precision barely matters there; expert bytes and the number of
  distinct experts do (sections 4 and 6).

---

## 2. Other ways to split the model across four Sparks

### What engines support

| Layout | vLLM | This model in vLLM | Others |
| --- | --- | --- | --- |
| Tensor-parallel across hosts (`--nnodes`, `mp`) | Yes **[code]** | Validated mode | Hyperflare Orbit: tensor-parallel over ring, chain or switch **[code]** |
| Pipeline-parallel across hosts, alone or with tensor-parallel | Yes, documented with `--nnodes` **[code]**; runs one batch per stage in flight **[code]** | Class declares `SupportsPP`; not validated **[code]** | llama.cpp RPC layer split **[forum]** |
| Data-parallel attention with tensor- or expert-parallel experts | Yes **[code]** | "Not tested" in the upstream PR **[pr]** | SGLang lists DP+EP for this model **[pr]** |
| Expert parallelism | Yes, needs data parallel **[code]** | b12x experts do not support it (local sweep note) | |
| Decode context parallelism (shards the KV cache, not the work) | Yes **[code]** | Implemented in the model's sparse attention **[code]** | Hyperflare PR, open **[pr]** |

Sources: vLLM at commit `ca8a384c` (the merge of PR 75326):
https://github.com/vllm-project/vllm/blob/ca8a384c54e9f6dd680e9c79d8026667dd28de05/docs/serving/parallelism_scaling.md ,
https://github.com/vllm-project/vllm/blob/ca8a384c54e9f6dd680e9c79d8026667dd28de05/docs/serving/data_parallel_deployment.md ,
https://github.com/vllm-project/vllm/blob/ca8a384c54e9f6dd680e9c79d8026667dd28de05/vllm/config/vllm.py
(`max_concurrent_batches`: "PP requires PP-size concurrent batches to fill the pipeline"),
https://github.com/vllm-project/vllm/pull/75326 ,
https://github.com/local-inference-lab/hyperflare-recipes/pull/538 ,
https://github.com/sgl-project/sglang/pull/59465 .

### The rule

A layout is as fast as the bytes it makes one Spark read per step. Tensor-parallel 4 divides
every byte by four. No other layout does. **[estimate]**

| Layout | One user: GB per Spark on the critical path (BF16) | One user vs TP4 | 16 users, 3 drafts vs TP4 | Output | Effort | Risk | Switch |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| **Tensor-parallel 4 (today)** | 8.5 | 1.0 | 1.0 | reference | none | none | no |
| Pipeline 4 | 34.0 in series | about 3 to 3.5x slower | about half | reordering | days | unvalidated for this model | no |
| Pipeline 2 x tensor 2 | 17.0 in series | about 2x slower | about 30 to 50% lower | reordering | days | unvalidated | no (ring pairs suffice) |
| Data-parallel 4 attention + tensor-parallel experts | 30.8 | about 3.5x slower | about a third lower | reordering | days | untested upstream; trunk replicated, about 86 GiB per Spark | yes (all-to-all) |
| Data-parallel + expert-parallel | as above, plus unbalanced experts | worse | no better | reordering | days | b12x has no expert parallelism | yes |
| Two replicas, tensor-parallel 2 each | 17.0 | about 2x slower per step | about a quarter lower | lossy (needs a smaller checkpoint) | days | 4 GiB free reported | no |
| Four replicas, one Spark each | whole model on one Spark | similar step time with 2-bit experts | 4 to 8 users in total | heavily lossy | days | different engine | no |

Reasoning for the sixteen-user column: one batch of 64 positions touches about 367 distinct
experts per layer once. Two batches of 32 touch about 240 each, 480 in total, and each batch
also pays the fixed trunk read. Splitting the batch reads more.

### Measured evidence on the same hardware

`christopherowen/spark-ds41f` serves DeepSeek V4.1 Flash on Sparks with vLLM and qualifies
fifteen layouts. **[card]**

- Pipeline 2 x tensor 2 on a four-Spark ring against tensor-parallel 4, same suite: one user
  56.7 ms per step against 25.1; prose at 16 users 354 to 367 tok/s against 657; code at 16
  users 449 against 874. Their conclusion: "each stage has half the TP memory bandwidth", and
  at 8 to 16 users "splitting into two microbatches reads nearly all active experts twice".
  https://github.com/christopherowen/spark-ds41f/blob/main/experiments/2026-11-20-pp2-tp2/README.md
- It needed three vLLM patches for that model, including a scheduler fix: without it,
  concurrent requests fall into one micro-batch and leave alternate pipeline steps empty.
- **Ring against switch, tensor-parallel 4: 90.1 / 282.1 / 375.5 tok/s against 90.1 / 281.4 /
  373.6 at 1 / 16 / 32 users.** No difference. https://github.com/christopherowen/spark-ds41f
- Tensor-parallel scaling in the same table: one Spark 18.4 tok/s, two 41.1, three 71.5, four
  90.1, eight 131.2 for one user. Decode speed follows the number of Sparks sharing the reads.

Other practitioners:

- llama.cpp RPC on two Sparks, layer split: Qwen3-235B-A22B decodes at 15.5 tok/s on one Spark
  and 14.6 (layer split) or 14.1 (row split) on two. The author's reading: one Spark's
  bandwidth already covers the active parameters, so splitting adds only communication.
  **[forum]** https://dev.classmethod.jp/en/articles/dgx-spark-two-node-clustering/
- A 550B-A55B model at 2 bits over llama.cpp RPC on two Sparks: about 5.2 tok/s, "decode is
  RPC-round-trip-bound". **[forum]**
  https://forums.developer.nvidia.com/t/nemotron-3-ultra-550b-a55b-2-bit-gguf-across-2x-dgx-spark-via-llama-cpp-rpc-it-works-5-tok-s/372342
- A benchmark page advises that two replicas of a one-unit model beat one split model. That
  holds for models that fit one unit. It reports no pipeline or replica measurement. **[card]**
  https://petronellatech.com/ai/llm-benchmarks/hardware/gb10-cluster-benchmarks/

### What fits in memory

Checkpoint size by trunk precision. Experts stay MXFP4 (200.81 GiB); embedding, head, drafter
and vision stay as shipped unless stated. **[estimate]**

| Trunk | Trunk GiB | Whole checkpoint | No vision | No vision, MXFP8 head | No vision, no drafter | Per Spark at TP2 (range) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| BF16 | 24.97 | 240.5 | 237.4 | 236.0 | 231.3 | 115.6 to 120.3 |
| MXFP8 | 12.88 | 228.4 | 225.3 | 223.9 | 219.2 | 109.6 to 114.2 |
| NVFP4 | 7.02 | 222.6 | 219.4 | 218.1 | 213.3 | 106.7 to 111.3 |
| MXFP4 | 6.63 | 222.2 | 219.0 | 217.7 | 212.9 | 106.5 to 111.1 |

- The MXFP8 row matches a published conversion: 228.4 GiB. **[card]**
  https://huggingface.co/nivvis/NemoChonk-Flash-Preview-REAP-283B-A24B-MXFP8
- A Spark has about 121 GiB usable (engine survey). One full 1M-token context needs about
  7.7 GiB of KV per Spark (design note). Engine overhead, graphs and the OS take several more.
- **So on two Sparks the unpruned model leaves 7 to 14 GiB per Spark for everything else, at
  best.** It can load; it cannot serve a long context safely. The experts set the floor:
  100.4 GiB per Spark before anything else.
- The only report of Flash on two Sparks re-quantises the experts to 3 bits at load:
  89.79 GiB per Spark, 262K context, 3.7 to 4.4 GiB of memory left, 38.0 tok/s for one user,
  79 to 94 at four, 137.5 at eight. Quality evidence is 49 of 50 GSM8K questions. **[card]**
  https://github.com/ericlewis/spark-nemochonk
- Checkpoints small enough for two Sparks with headroom are in section 4: width-pruned
  196 GiB, expert-pruned 158.5 GiB, EXL3 3 bpw 155 GiB.
- Fewer than two: one Spark needs 2-bit experts (section 4).

**Verdict.** Keep tensor-parallel 4. The switch does not change this.

---

## 3. Speculation beyond the built-in 3-token drafter

### What vLLM has at commit `ca8a384c` (2026-12-18)

Read in `vllm/config/speculative.py` and `vllm/v1/worker/gpu/spec_decode/`. **[code]**
https://github.com/vllm-project/vllm/blob/ca8a384c54e9f6dd680e9c79d8026667dd28de05/vllm/config/speculative.py

| Setting | What it does | For this model |
| --- | --- | --- |
| `num_speculative_tokens_per_batch_size` | Draft count chosen from the batch size, as `(from, to, count)` ranges | Generic; should work **[untested]** |
| `rejection_sample_method: "block"` | Block verification: judges the drafts jointly; same output distribution | Generic **[untested]** |
| `draft_sample_method: "probabilistic"` | Samples drafts and accepts with min(1, p/q) | Supported for draft-model methods |
| `use_local_argmax_reduction` | Greedy draft token found per rank; avoids gathering 262,144-wide draft logits | Model can opt in; one recipe reports a shard-index bug in `mtp.py` **[card]** |
| `enable_adaptive_verification` | Verifies fewer drafts when an online estimator predicts rejection | Documented for MTP; this model lacks the hooks, see below |
| `draft_early_exit` | Stops drafting inside the step, in a CUDA-graph loop | Needs the above, and a multicast all-gather |
| `index_share_for_mtp_iteration` | Later draft passes reuse the first pass's sparse-attention indices | Not implemented in this model's drafter **[code]** |
| `method: "suffix"`, `"ngram"`, `"ngram_gpu"` | Drafts copied from the prompt or from earlier responses | Alternatives to MTP, not additions |
| `rejection_sample_method: "fly"`, synthetic acceptance | Lossy acceptance | Changes the output; excluded here |

Combining methods (MTP plus n-gram) is an open feature request. **[issue]**
https://github.com/vllm-project/vllm/issues/46977

### Options

| # | Option | Mechanism | Expected gain here | Output | Effort | Risk | Switch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | Re-measure draft count with repeats; set it per batch size | Each draft costs about 7.5 ms (below). Position 3 is accepted 22% of the time **[here]** | 0 to 5%, both loads **[estimate]** | same distribution | hours | none | no |
| S2 | Block verification with probabilistic drafts | Paper: 5 to 8% wall-clock over token-by-token verification, never worse **[paper]** | up to 5 to 8% at temperature above 0; nothing at temperature 0 | same distribution | hours (flags) | probabilistic drafts gather full draft logits each pass | no |
| S3 | N-gram lookup in front of the drafter | If the last 12 to 16 tokens occur earlier in the context, copy what followed and skip the drafter passes **[pr]** | +15 to 28% on edit and copy-heavy prompts, +3 to 4% general, one user only | same distribution | days (port an open PR) | PR untouched since October | no |
| S4 | Suffix decoding instead of the drafter | Suffix tree over prompts and past outputs; up to 5.3x on agentic benchmarks in the paper **[paper]** | unknown; loses the drafter's 68% first-token acceptance on new text | same distribution | hours (flag) to A/B | may be slower on prose | no |
| S5 | Adaptive verification width | Verify only the drafts likely to be accepted; saves 4.9 ms per trimmed position | 0 to 8% for one user, more at 4 to 16 users **[estimate]** | same distribution | 1 to 2 weeks | can cost 10 to 14% when acceptance is already high **[pr]** | no |
| S6 | Draft early exit | Stop drafting when the next draft is not worth it | within 1 to 3% of the best fixed count **[pr]** | same distribution | weeks | its all-gather needs multicast, which Sparks lack across hosts **[pr]** | no |
| S7 | Tree or multi-candidate drafting | Verify several candidates per position | negative here **[estimate]** | same distribution | weeks | | no |
| S8 | Local argmax for greedy drafts | Skip the 1 MiB draft-logit gather per pass | 1 to 2% **[estimate]** | same distribution | hours | reported shard-index bug | no |
| S9 | Index sharing across draft passes | Skip the indexer on passes 2 and 3 | small at short context; grows with context **[estimate]** | drafts change, output distribution does not | days | | no |
| S10 | More than 3 drafts | Hyperflare allows 7 with adaptive width | none at fixed depth: acceptance at depths 4 to 7 is 27, 15, 9, 9% of those reached **[card]** | same distribution | | | no |

"Same distribution" means lossless in vLLM's sense: the target verifies every token. Batch
shape changes still move near-ties, as the repeatability note found for other changes.
https://github.com/vllm-project/vllm/blob/ca8a384c54e9f6dd680e9c79d8026667dd28de05/docs/features/speculative_decoding/README.md

Sources and details:

- **S2.** Sun et al., "Block Verification Accelerates Speculative Decoding".
  https://arxiv.org/abs/2403.10444 An open vLLM PR proposes making `block` and
  `probabilistic` the defaults for neural drafters. https://github.com/vllm-project/vllm/pull/74644
  Mistral's card recommends temperature 1.0, so this applies to normal use.
  https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview
- **S3.** vLLM PR 60615, open, measured on one DGX Spark with a different MoE model and MTP 3:
  copy probe 52.5 to 67.4 tok/s, code editing 51.8 to 60.9, SPEED-Bench +4.0% at temperature 0
  and +2.8% at 1. Copies are accepted at 0.90 / 0.83 / 0.78 by position against the drafter's
  0.76 / 0.56 / 0.39. Lookup costs 3.6 us per step. Batches of more than one request are
  unchanged by design. https://github.com/vllm-project/vllm/pull/60615
  On this cluster the gain per matched step should be larger than on one Spark: a matched step
  yields about 3.5 tokens for four positions and no drafter passes, against 2.3. **[estimate]**
- **S4.** SuffixDecoding, NeurIPS 2025. https://arxiv.org/abs/2411.04975 vLLM method `suffix`.
  An open RFC would feed OpenAI "Predicted Outputs" through the same path.
  https://github.com/vllm-project/vllm/issues/75611
- **S5, S6.** vLLM docs say adaptive verification supports MTP through an online acceptance
  estimator. https://github.com/vllm-project/vllm/blob/ca8a384c54e9f6dd680e9c79d8026667dd28de05/docs/features/speculative_decoding/adaptive_verification.md
  The sibling "Nemotron Shortcut" model (same sparse and linear attention family) needed a
  dedicated PR: before it "the server does not start with either option". It lists three
  missing hooks. This model's `sparse_mqa.py` has none of the three (`UNIFORM_BATCH` graphs, no
  `supports_device_cpu_query_lens_mismatch`, no `update_draft_decode_metadata`). **[code]**
  https://github.com/vllm-project/vllm/pull/75706
  That PR also shows the cost when nothing can be trimmed: 463 to 397 tok/s for one user on
  B200, and 14% lower throughput per GPU on H200. Early exit: +9 to 11% over adaptive
  verification at 7 drafts, but "within 1.0% to 2.7%" of the best fixed count. Its loop "may
  hold no NCCL launch", so it gathers draft logits through symmetric memory, which "needs
  multicast". https://github.com/vllm-project/vllm/pull/63030
- **S5 literature.** SpecDec++ stops drafting when predicted rejection is likely: 7 to 11%
  over a fixed length, with a trained prediction head. https://arxiv.org/abs/2405.19715
- **S7.** vLLM's tree verification is for parallel drafters and still in draft.
  https://github.com/vllm-project/vllm/pull/73225 On this cluster a sibling candidate costs a
  full position (4.9 ms) and pays only when the first candidate is rejected (32%) and the
  second is right: about 0.1 token for 4.9 ms, below the 0.03 tokens per ms the step already
  averages. **[estimate]**
- **S10.** Per-depth acceptance from the Hyperflare package's validation run: 71.0, 46.9, 29.7,
  27.3, 15.2, 9.1, 9.1%. The first three agree with ours (68, 38, 22).
  https://huggingface.co/rickybrent/NemoChonk-Flash-422B-A24B-Preview-HYPERFLARE-TP4-gb10

### Why a third draft token "costs 9.6 ms"

How vLLM drafts with this model: **[code]**
https://github.com/vllm-project/vllm/blob/ca8a384c54e9f6dd680e9c79d8026667dd28de05/vllm/v1/worker/gpu/spec_decode/mtp/speculator.py

- The first draft comes from a drafter "prefill" over the positions the target just verified.
- Each further draft is one more pass through the drafter layer and the draft head. vLLM warns
  that more than one draft "will run multiple times of forward on same MTP layer".
- The target then verifies drafts + 1 positions.

Cost of one more draft on this cluster: **[estimate]**

| Part | Bytes per Spark | ms at 216 GB/s |
| --- | ---: | ---: |
| One more target position: 10 experts in each of 36 layers | 1.053 GB | 4.9 |
| One more drafter pass, NVFP4 head: drafter dense 0.12 GiB, experts 0.03, head 0.19 | 0.37 GB | 1.7, plus its collectives and launches |
| **Total** | | **about 7 to 8** |

Measured increments **[here]**: 9.4, 3.5, 9.6 ms. Mean 7.5 ms.

- The third draft is in line. The second is about 3 to 4 ms cheaper than the bytes allow.
- Splitting by the four-user run: the drafter's share is 4.5 ms with 1 draft, 3.2 with 2 and
  7.9 with 3. That is not monotonic, which points at the measurement, not the design.
- Each setting was one request of 600 tokens. A 3 ms error on the 2-draft row would make 2 and
  3 drafts equal (28.8 against 28.6 tok/s). **The "two beat three" result needs repeats.**
- Candidate real effects to check with a profile: the target pads 3 positions to a 4-wide
  graph; one sequence with four positions takes different sparse- and linear-attention paths
  from four sequences with one; the drafter must also write cache entries for every verified
  position (Hyperflare calls this "absorb" and sizes it separately).
  https://github.com/local-inference-lab/hyperflare-recipes/pull/534
- For scale: DeepSeek-V3 trained one MTP depth and reports 85 to 90% acceptance of the second
  token and 1.8x speed. https://arxiv.org/html/2412.19437 This model trains depth 3
  (`mtp.depth` in `params.json`) and still accepts the first draft only 68 to 71% of the time.

---

## 4. Smaller or re-quantised checkpoints

All quality numbers are self-reported against the original checkpoint. Sizes are from the
Hugging Face API on 2026-12-19. https://huggingface.co/api/models?search=NemoChonk-Flash

| Checkpoint | What changed | Size | Quality reported | Runs on | Speed reported |
| --- | --- | ---: | --- | --- | --- |
| `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300` | Expert width cut in 16 early layers (all 512 experts kept), dense to MXFP8 | 195.6 GiB | KL 0.0095, top-1 99.26%, perplexity +0.46% | Mistral fork + 14-line patch | 127.7 to 136.2 tok/s on one B300 |
| `nivvis/NemoChonk-Flash-Preview-REAP-283B-A24B-MXFP8` | 34% of experts removed (512 to 336), trunk MXFP8 | 158.5 GiB | KL 0.173, top-1 88.52%. MXFP8 trunk alone: KL 0.025, top-1 96.35%, 228.4 GiB | Mistral fork | none |
| `Mia-AiLab/...-EXL3-3.0bpw` | EXL3 3.06 bpw | 154.3 GiB | KL 0.0027, top-1 98.57%, 441K tokens | ExLlamaV3 1.7.1 | none |
| `raulwesche/...-EXL3-3.0bpw` | EXL3 3.0 bpw experts, BF16 trunk | 182.1 GiB | 12.4% mean relative error per layer | "REXL3 SM121 engine", two Sparks | none |
| `tekosML/...-EXL3-1.90bpw` | EXL3 1.9 bpw experts, 6 bpw rest | 111.2 GiB | none | Hyperflare, one Spark (107.5 GiB resident) | none |
| `Baekpica/...-VQ-GGUF` | Vector-quantised experts at 1.6 to 2.6 bpw, Q4_K trunk | 109.3 GiB | KL 0.028 and top-1 94.3% on generated text; KL 0.117 on documents | own Rust engine, one Spark | 37.0 tok/s with 3 drafts, 17.45 without, at 64K context |
| `RTorney/...-Strata-Q148` | 3-tier quantisation | 155.2 GiB | median KL 0.007, top-1 89.8% | own format | none |
| `Xylolabs/...-GGUF` | GGUF ladder | 92 to 233 GB | KL 0.071 at 3.73 bpw, 0.47 at 2.62 bpw | llama.cpp | none |
| `magnitudedev/...-GGUF` | GGUF IQ3_XXS, IQ2_XXS | 175.5, 124.7 GB | KL 0.019 and 0.069 | llama.cpp | none |
| `ggml-org/...-GGUF` | MXFP4 experts with Q8_0 rest; a Q2_K variant | about 238 GiB | none | llama.cpp | none |
| `Xylolabs/...-NVFP4` | Experts MXFP4 to NVFP4, trunk BF16 | 251.4 GiB (larger) | KL 0.0033 weights only; 0.030 with 4-bit activations | compressed-tensors | none |
| `MrKingLollipop/...-Coder-280B-...` | 336 coding experts kept, 2-bit | 73.7 GiB | none | MLX, Apple only | none |
| `infosave/...-cmf`, `WaveCut/...-NInfer-all`, `*-RAD`, `*-Sushi`, MLX repos | other engines' formats | | | not vLLM, not Spark | |

Card URLs: https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300 ,
https://huggingface.co/nivvis/NemoChonk-Flash-Preview-REAP-283B-A24B-MXFP8 ,
https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw ,
https://huggingface.co/raulwesche/NemoChonk-Flash-422B-A24B-EXL3-3.0bpw ,
https://huggingface.co/tekosML/NemoChonk-Flash-422B-A24B-Preview-EXL3-1.90bpw ,
https://huggingface.co/Baekpica/NemoChonk-Flash-422B-A24B-Preview-VQ-GGUF ,
https://huggingface.co/RTorney/NemoChonk-Flash-422B-A24B-Strata-Q148 ,
https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-GGUF ,
https://huggingface.co/magnitudedev/NemoChonk-Flash-422B-A24B-Preview-GGUF ,
https://huggingface.co/ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF ,
https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-NVFP4 .

What matters for this cluster:

- **The width-pruned checkpoint is the interesting one.** It reports that in the early MoE
  layers most expert neurons are dead: in layer 16, 4,725 to 5,510 of 7,168 neurons in every
  expert have a weight scale below 2^-15. It removes 34.07 GiB of experts (17%) with native
  MXFP4 kept, and its stated loss is the size of our MXFP8 trunk setting. On this cluster 17%
  fewer expert bytes is about 0.8 ms per position: about +4% for one user and +12 to 15% at
  sixteen. **[estimate]** It also fits two Sparks (98 GiB each), which does not help
  (section 2). Not checked: whether Humming accepts its per-layer widths at tensor-parallel 4
  (a quarter of several widths is not a multiple of 128).
- **The same card measured EXL3 on the same GPU:** mixed 3.0/3.5 bpw EXL3 ran at 66.7 to
  67.9 tok/s for one user against 127.7 to 136.2 for native MXFP4, with higher loss. Sub-4-bit
  formats save memory but decode slower per byte on Blackwell.
- **Online 3-bit experts** (not a published checkpoint, a load-time option in a recipe):
  Humming `uint3`, 25% fewer expert bytes, 49 of 50 GSM8K as the only quality evidence.
  **[card]** https://github.com/ericlewis/spark-nemochonk
- **Expert pruning (REAP) is too lossy here** by its own numbers.

### The Nano sibling

`mistralai/NemoChonk-Nano-95B-A7B-Preview`: 95.2B total, 6.7B active, same architecture, MXFP8
trunk as shipped. **[card]** https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview

| | Flash | Nano |
| --- | ---: | ---: |
| Artificial Analysis Intelligence Index v5.0.2 (cards) | 40.4 | 35.7 |
| Terminal-Bench 4.1 (cards) | 44.4 | 32.8 |
| One Spark, one user | does not fit | 25 to 27 tok/s stock (local sweep); 71 tuned NVFP4 **[card]** |
| One Spark, 4 users | | 165 tok/s **[card]** |
| Two Sparks, one user | | 112 to 116 tok/s **[card]** |

https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark ,
https://github.com/claidler/nemochonk-nano-95b-dgx-spark (repository descriptions only).
Four independent Nano replicas would give roughly three times Flash's sixteen-user
throughput, at a model that scores 5 to 12 points lower. **[estimate]** A different product,
not a speed patch.

---

## 5. Other engines

| Engine | State for this model | Multi-host | Reported speed on Sparks | What stops it |
| --- | --- | --- | --- | --- |
| **Hyperflare** (`NVIDIA/hyperflare-inference`, Rust, Apache-2.0) | `mistral5` recipe merged for Nano. Flash support is one closed PR (532, which the community package carries) and one open PR (540). Packages exist for one GB300, four RTX PRO 6000 and, from a community member, four Sparks | Orbit: tensor-parallel over RoCE ring, chain or switch | Flash, four Sparks, ring: 37.8 (prose) and 42.7 (code) tok/s end to end for one user; 107.6 at four; 13.5K prefill at 2,822 tok/s | Nothing; see risks below |
| SGLang | Open PR with a Day-0 image; tested on GB300 and B300 | tensor-parallel; DP+EP listed | none | Not merged; no SM121 run; no multi-host Spark path |
| TensorRT-LLM | One open PR adds the clamped activation to its MoE kernel "for Mistral 5 Flash" | MPI | none | No model definition found |
| llama.cpp | Merged, with the drafter | RPC, layer or row split | Flash on Metal 10.87 / 17.75 tok/s; no Spark figure. Comparable models over RPC on two Sparks: 5 to 15 tok/s | RPC splits by layer, so no bandwidth gain; needs two Sparks for the 238 GiB GGUF |
| ExLlamaV3 / TabbyAPI | Nano support in `dev` since 2026-12-19; community Flash quants exist | none | none | Single host; needs a 2-bit quant to fit one Spark |
| REXL3 (Rust engine for EXL3) | One Flash quant card names it | two-node recipes for other models | none | No Flash support found in its repo |
| `Baekpica/ds4-dfm-rs` (Rust, one Spark) | Flash with its own VQ GGUF | none | 37.0 tok/s with 3 drafts at 64K; 1M prefill in 14 min | One sequence at a time with drafts; 2-bit experts |
| TensorFold | Open PR for a Zig engine; Nano measured only | none | none for Flash | (local sweep, not re-checked) |
| MLC, exo | nothing found | | | |
| NInfer, cortiq, Radiance, MLX | other hardware | | | |

Sources: https://github.com/NVIDIA/hyperflare-inference ,
https://github.com/local-inference-lab/hyperflare-recipes/blob/main/docs/models/mistral.md ,
https://huggingface.co/rickybrent/NemoChonk-Flash-422B-A24B-Preview-HYPERFLARE-TP4-gb10 ,
https://github.com/sgl-project/sglang/pull/59465 ,
https://github.com/NVIDIA/TensorRT-LLM/pull/24332 ,
https://github.com/ggml-org/llama.cpp/pull/35028 , https://github.com/ggml-org/llama.cpp/pull/35052 ,
https://github.com/turboderp-org/exllamav3/issues/789 , https://github.com/REXL3/REXL3 ,
https://github.com/Baekpica/ds4-dfm-rs .

### Hyperflare in more detail

- **What it is.** "A local inference server for NVIDIA SM103/SM120/SM121 GPUs", "a research
  prototype". Python prepares a core (kernels tuned, CUDA graphs captured); a Rust runtime
  serves it with no Python. It uses the same b12x kernels this repo vendors; b12x's RDMA helper
  thread carries its name (`flare-roce`). **[code]**
- **The four-Spark package** (publisher: a community member, not NVIDIA): tensor-parallel 4
  "over the ConnectX-7 RoCE ring" (`--roce-ring --roce-proxy`), 1M context, 16 requests,
  MXFP8 GDP projections, MXFP8 draft head, target head BF16, adaptive drafting up to 7.
  71.17 GiB of device memory per Spark, 6 to 7 GiB free, cold boot 117 s. **[card]**
- **Its speed against ours.** 37.8 to 42.7 tok/s end to end against our 34.5 with the same
  GDP precision, on different prompts. Four users: 107.6 against 89.8. Not like for like.
- **Mechanisms it has that vLLM lacks for this model** **[code]** **[pr]**:
  - adaptive verification width from draft confidence, on the GPU;
    https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/scheduling-runtime-design.md
  - routed experts on a side stream, overlapping the all-reduces of the mixer and shared
    expert;
  - sampling, verification and log-probabilities on per-rank vocabulary shards, exchanging
    32-word summaries instead of 262,144-wide logits (+4 to 6% on two GPUs);
    https://github.com/local-inference-lab/hyperflare-recipes/pull/535
  - decode context parallelism for the single-head KV cache (open).
    https://github.com/local-inference-lab/hyperflare-recipes/pull/538
- **Output.** Its expert kernels quantise activations to MXFP8 (W4A8), like the b12x run this
  repo measured and did not adopt. Lossy against our reference, by an unmeasured amount.
  Trunk precision in the package is not stated.
- **Risks.** Its own docs list Mistral 5 tensor-parallel 4, cross-node RoCE and SM121 as
  "declared but unqualified", and ring transport as qualified for one other model only. Open
  bugs on this model: forced `tool_choice` returns HTTP 500; `thinking_token_budget` ignored.
  The package is 259 GiB signed by an unknown publisher; building a core from the open recipe
  avoids trusting it. https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/TODO.txt ,
  https://github.com/local-inference-lab/hyperflare-recipes/pull/532 ,
  https://github.com/local-inference-lab/hyperflare-recipes/pull/540 ,
  https://github.com/NVIDIA/hyperflare-inference/issues/1258 ,
  https://github.com/NVIDIA/hyperflare-inference/issues/1257
- **Effort:** days for a trial in a window. **Switch:** not needed.

### Comparable large MoE models on four Sparks, for scale

| Model, engine | One user | Many users | Source |
| --- | ---: | --- | --- |
| DeepSeek V4.1 Flash, vLLM + patches, ring | 90.1 | 282 at 16 | https://github.com/christopherowen/spark-ds41f |
| DeepSeek V4.1 Flash, dedicated engine | 80.8 | 232 at 8 | https://petronellatech.com/ai/llm-benchmarks/hardware/gb10-cluster-benchmarks/ |
| GLM 5.3 Flash NVFP4, vLLM | 25.3 | 221 at 32 | same page |
| Inkling 2 Small 594B | 36.5 prose, 59.3 code | 62 at 4 | same page |
| Mistral 5 Flash, Mistral fork, ring | about 35 | about 115 at 8 | https://github.com/leo-dcfa/mistral5-flash-vllm-4x-spark |
| Mistral 5 Flash, NVFP4 trunk and head, vLLM + patches | 57.6 | 199 at 8 | https://github.com/ericlewis/spark-nemochonk |

DeepSeek V4.1 Flash activates 16B parameters at decode against 24B here and its step is
18.8 ms on the same Sparks. It shows what a tuned stack reaches, not what this model can.

---

## 6. Model-level methods: less work per token without retraining

Only methods with published evidence. All are lossy.

| # | Method | Mechanism | Published result | Expected here **[estimate]** | Effort | Risk | Switch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M1 | Batch-aware expert routing: OEA | Each token keeps its top k0 experts, then adds lower-ranked ones only if another token in the batch already loaded them | MoE layer latency -39% at batch 16 (k0 3 of 8), -15% on a tensor-parallel 235B model; no significant loss on most benchmarks, about -2 on one **[paper]** | 16 users: 64 positions fall from about 367 to about 270 distinct experts at k0 6 of 10: +20 to 27%. One user with drafts: +5 to 10% | days: a router patch | accuracy; needs a task eval | no |
| M2 | Same idea: XShare | Pool of experts chosen per batch; a variant for speculative decoding picks per request | Up to 30% fewer experts; +13 to 14% throughput at batch 4 with 3 drafts; accuracy near baseline with a 1-expert warm-up **[paper]** | as M1 | days | as M1 | no |
| M3 | Same idea: Lynx | Remaps low-confidence assignments onto experts already active | 1.09 to 1.30x lower latency, within 1 point; "decode latency scales with the total number of experts activated across the batch" **[paper]** | as M1 | days | as M1 | no |
| M4 | Lower top-k everywhere | Route to fewer experts per token | LExI: per-layer top-k, data-free; layers differ in sensitivity **[paper]**. On this model, a recipe runs top-6 of 10 with 49 of 50 GSM8K as its only evidence **[card]** | top-6: 40% fewer expert bytes per position: one user about +8%, 16 users +20 to 25% | hours (the recipe has a patch) | weak evidence on this model; Lynx found plain top-k reduction "ineffective" | no |
| M5 | Dynamic expert skipping | Skip an expert when its weight is below a per-layer fraction of the top one | 1.08x on Mixtral for about -1 accuracy point **[paper]** | small; this router renormalises sigmoid scores | days | | no |
| M6 | Whole-expert pruning (REAP) | Remove experts by router-weighted activation | "near-lossless" on code at 50% for two other models **[paper]**; on this model top-1 falls to 88.5% at 34% **[card]** | No speed gain: a token still routes to 10 experts | | high | no |
| M7 | Expert width pruning | Remove dead neurons inside experts | This model: -17% expert bytes, KL 0.0095 with MXFP8 dense **[card]** | one user about +4%, 16 users +12 to 15% | days to a week | kernel width support | no |
| M8 | Layer skipping as a drafter (SWIFT) | Skip layers of the target to draft; the full model verifies | 1.3 to 1.6x, same distribution **[paper]** | negative: the built-in drafter costs about 2.6 ms per draft | | | no |
| M9 | Early exit, expert merging | | Early exit needs trained exits; merging loses to pruning on generative tasks **[paper]** | none | | | |

Sources: OEA https://arxiv.org/html/2511.02237v1 , XShare https://arxiv.org/html/2602.07265v1 ,
Lynx https://arxiv.org/abs/2411.08982 , LExI https://arxiv.org/html/2509.02753v1 ,
Lu et al. (skipping) https://arxiv.org/abs/2402.14800 , REAP https://arxiv.org/abs/2510.13999 ,
SWIFT https://arxiv.org/abs/2410.06916 .

Why M1 to M3 fit this cluster: OEA models MoE latency as a fetch cost per activated expert
plus a compute cost per token, and finds latency linear in activated experts (R^2 above 0.99)
when memory-bound. That is the regime section 1 measures here. The published gains are on
128-expert, top-8 models; this model's 512 experts and top-10 leave more room at 64 positions.

---

## 7. Rankings (this half only)

### One user, decode speed

1. **Speculation settings, flags only (S1, S2).** Repeat the draft-count measurement; try
   block verification with probabilistic drafts at temperature 1. Lossless. 0 to 8%. Hours.
2. **N-gram lookup in front of the drafter (S3).** Lossless. +15 to 28% on edit and
   copy-heavy work, +3 to 4% otherwise, measured on a Spark. Days.
3. **A Hyperflare trial.** The only other engine with a ring transport and numbers for this
   model on this hardware: 37.8 to 42.7 tok/s self-reported. Lossy (W4A8). Days. Also the
   quickest way to learn what adaptive verification and comm/compute overlap are worth before
   porting either to vLLM.
4. **Adaptive verification width for this model (S5).** Lossless. 0 to 8%, and it can lose
   when acceptance is high. One to two weeks.
5. **Fewer expert bytes per position: width-pruned experts (M7) or in-request expert sharing
   (M2).** Lossy. +4 to 10%. Days to a week.

Not on the list: any other layout, tree drafting, more than three drafts, llama.cpp, EXL3.

### Sixteen users, throughput

1. **Batch-aware expert routing (M1 to M3).** +20 to 27% **[estimate]**. Lossy; needs a task
   evaluation. Days.
2. **Draft count by batch size, then adaptive verification (S1, S5).** Lossless. +5 to 10%
   **[estimate]**: at 64 positions each trimmed draft saves expert traffic directly.
3. **Smaller experts: width pruning (M7), or 3-bit experts.** +12 to 18% **[estimate]**. Lossy.

### Unconventional, worth a test

- **U1. Slope-and-intercept profiling without a profiler.** Run 1, 2, 3, 4, 6, 8 users with
  no drafter and fit step time against positions. The slope is the expert cost per position
  (a live bandwidth reading); the intercept is the fixed cost. Repeat after each patch: a
  trunk change must move the intercept, an expert change the slope, an all-reduce change the
  intercept only. Section 1 did this from two points; six points would settle the 216 GB/s
  figure and the 52 ms. Hours, no code.
- **U2. Long copies with variable verification width.** The n-gram PR copies only as many
  tokens as the drafter depth because the scheduler fixes the width. Here a copied position
  costs 4.9 ms and is accepted about 80 to 90% of the time, six times the tokens per ms the
  step averages. When the match is long, verifying 8 to 16 copied tokens in one step is the
  best trade this hardware offers. It needs S3 and variable-width verification (S5).
- **U3. Check the dead-neuron claim from the scale tensors alone.** The expert `weight_scale`
  tensors are 5.9 GiB of the checkpoint. Counting, per layer, the neurons whose largest scale
  is below 2^-15 in every expert reproduces or refutes the width-pruning card without a GPU.
  From the card's own minimum counts, removing only strictly dead neurons saves about 4% of
  expert bytes; the card's 17% comes from an energy ranking that goes further. **[estimate]**
- **U4. Verify fewer drafts than are drafted.** On datacenter GPUs the draft pass is the
  cost and the verification row is free; early exit targets the first. Here it is reversed:
  a drafter pass is about 2.6 ms and a row 4.9 ms. Adaptive verification without early exit
  captures most of the value and avoids the multicast requirement.

---

## 8. Where this disagrees with the brief and the earlier notes

- **"The third draft token costs 9.6 ms and we do not know why."** The bytes predict 7 to
  8 ms per draft. The unexplained number is the 3.5 ms for the second (section 3).
- **Engines to consider.** The brief lists llama.cpp, SGLang, TensorRT-LLM, ExLlamaV3 and
  Mistral's fork. It omits Hyperflare, which has the only other four-Spark ring result.
- **"No published recipe covers a ring"** (engine survey, section 7). Two now do: a vLLM-fork
  recipe on a ConnectX-7 ring (about 35 tok/s) and the Hyperflare package.
  https://github.com/leo-dcfa/mistral5-flash-vllm-4x-spark
- **"Flash on two Sparks: nobody reports it"** (community sweep). One recipe now does, with
  3-bit experts (section 2).
- **TensorRT-LLM "returned 0"** (community sweep). One open PR now names this model.
- **273 GB/s.** Use about 216 to 230 GB/s for planning. The spec figure has not been
  reproduced by anyone found.
- **The ceiling in the engine survey** assumed 150 to 230 GB/s and gave 18 to 27 steps a
  second on BF16. This note narrows it to 25 to 27, and puts the measured 17.5 at about 70%
  of that, not "two to three times below".
- **A switch.** For the layouts in this note it changes nothing. A comparable stack measures
  ring and switch equal at tensor-parallel 4.

## 9. Not verified

- Every community speed and quality number. None was reproduced.
- The split of the 57 ms step. It is arithmetic on five measurements; no profile exists.
- The count of all-reduces per step (92 to 130 is the design note's estimate).
- That each Spark reads exactly a quarter of every matrix, including the shared experts and
  the latent projections. Read from the layer classes, not traced.
- That the per-position cost is the same for one sequence with four positions as for four
  sequences with one. The drafter cost in section 3 rests on it.
- Whether `num_speculative_tokens_per_batch_size`, block verification and probabilistic
  drafts work with `mistral_large5_mtp`. Read in config code, not run.
- Whether adaptive verification refuses to start for this model. Inferred from the sibling
  model's PR and from three missing symbols in `sparse_mqa.py`.
- Whether the vLLM nightly in use (0.36.0rc1.dev217) contains every option in section 3. The
  code was read at the merge commit of PR 75326.
- Whether the n-gram PR (60615) still applies to current `main`. Last updated 2026-10-16.
- Hyperflare's trunk precision, expert activation precision on SM121, and any sixteen-user
  number for Flash. Its card says 8 and 16 users were not tested.
- Whether Humming accepts the width-pruned checkpoint's per-layer expert widths at
  tensor-parallel 4, and whether the pruning patch applies to upstream vLLM (it targets
  Mistral's fork).
- The Nano speeds on Sparks: taken from repository descriptions, READMEs not read.
- TensorFold, REXL3 and ExLlamaV3 support for Flash beyond what the table states.
- The batch-aware routing papers on a 512-expert, top-10, sigmoid-routed model. Their
  evidence is on 128-expert softmax routers.
- Searches that found nothing: a measured GB10 bandwidth figure from NVIDIA staff; any
  pipeline- or expert-parallel run of this model on any hardware; any EXL3 speed for Flash on
  Sparks; MLC or exo support; an explanation in any source of a non-linear cost for the third
  MTP draft.
