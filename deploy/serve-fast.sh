#!/bin/bash
# Start the gated spark-m5f:s25.1 production configuration across all four DGX Sparks
# (b12x 84fa0d61, sharded 8-bit stack, bit-exact BF12+CSR target lm_head, b12x W4A8 MoE,
# b12x SM121 CuTe-DSL GDP prefill, fused Triton GDP decode, shared-expert overlap,
# two-stage lm_head, integer copies of the dense layers for small steps, zero-skipping and shared reads in the routed experts,
# linear-attention state saved inside a prompt pass, long drafts copied from the conversation when one request runs alone,
# 16K batched tokens, 16 GiB KV cache, MTP-2 block/probabilistic with hybrid 2-bit/NVFP4 draft head).
#
#   deploy/serve-fast.sh [start|stop|status]
#
# DECODE_CODES=<directory on every Spark> uses GPTQ codes (README, "The integer codes"):
# 5 bits, with 4 for linear attention. Without it the copies are rounded at start-up, at DECODE_BITS (6).
set -uo pipefail
HERE=$(dirname "$(readlink -f "$0")")
case "${1:-start}" in
  stop|status) exec "$HERE/serve.sh" "$1" ;;
  start) ;;
  *) echo "usage: serve-fast.sh [start|stop|status]"; exit 2 ;;
esac

export IMAGE=${IMAGE:-spark-m5f:s25.1}
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-1048576}
export KV_GIB=${KV_GIB:-12}
export MAX_SEQS=${MAX_SEQS:-16}
export MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-16384}
export MOE_BACKEND=${MOE_BACKEND:-b12x}
export MTP=${MTP:-2}
export MTP_HEAD=${MTP_HEAD:-nvfp4}
export SPEC_EXTRA=${SPEC_EXTRA:-'"rejection_sample_method":"block","draft_sample_method":"probabilistic"'}
# 0123: a lone request whose last 16 tokens appeared earlier gets COPY_DRAFTS drafts copied from there, otherwise MTP drafts. 0 switches it off.
# The longer drafts make KV blocks larger (896 tokens); prefix-match-unit keeps cache hits at 128.
COPY_DRAFTS=${COPY_DRAFTS:-24}
if [ "$COPY_DRAFTS" -gt 0 ]; then
  SPEC_EXTRA+=",\"num_speculative_tokens_per_batch_size\":[[1,1,$COPY_DRAFTS],[2,$((MAX_SEQS > 1 ? MAX_SEQS : 2)),$MTP]]"
  MTP=$COPY_DRAFTS
  export EXTRA_ARGS="--prefix-match-unit 128 ${EXTRA_ARGS:-}"
fi

FAST_ENV="-e VLLM_HUMMING_BATCH_INVARIANT=1"
FAST_ENV+=" -e VLLM_ALLREDUCE_B12X_ROCE=1 -e VLLM_ALLREDUCE_B12X_ROCE_RING=1"
FAST_ENV+=" -e VLLM_ML5_TRUNK=mxfp8 -e VLLM_ML5_GDP=mxfp8 -e VLLM_ML5_LATENT=mxfp8 -e VLLM_ML5_LATENT_UP_SHARD=1"
FAST_ENV+=" -e VLLM_ML5_GDP_FUSED_DECODE=1 -e VLLM_ML5_GDP_B12X_PREFILL=1"
FAST_ENV+=" -e VLLM_ML5_LM_HEAD_BF12=1 -e VLLM_ML5_OVERLAP_SHARED_EXPERTS=1"
FAST_ENV+=" -e VLLM_ML5_MTP_DRAFT_LMHEAD_BITS=2 -e VLLM_ML5_MTP_DRAFT_LMHEAD_MAX_M=2"
FAST_ENV+=" -e VLLM_ML5_SPARSE_MQA_WARMUP=1 -e VLLM_ML5_SKIP_PLAIN_CHAT_GRAMMAR=1"
FAST_ENV+=" -e NCCL_PROTO=^LL128 -e NCCL_BUFFSIZE=2097152 -e OMP_NUM_THREADS=1 -e MALLOC_ARENA_MAX=2 -e CUDA_DEVICE_MAX_CONNECTIONS=32"
# 0117 to 0123; ZERO_SKIP_ROWS=0 or SAVE_STATE_IN_PASS=0 switches 0120 or 0121 off, HEAD_SHORTLIST=0 or DECODE_BITS=0 switches one off (all off is the s8 configuration).
FAST_ENV+=" -e VLLM_ML5_HEAD_SHORTLIST=${HEAD_SHORTLIST:-128}"
FAST_ENV+=" -e VLLM_ML5_DENSE_DECODE_BITS=${DECODE_BITS:-6} -e VLLM_ML5_DENSE_DECODE_GROUP=${DECODE_GROUP:-$([ -n "${DECODE_CODES:-}" ] && echo 64 || echo 128)} -e VLLM_ML5_DENSE_DECODE_MAX_M=${DECODE_MAX_M:-48}"
[ -z "${DECODE_CODES:-}" ] || FAST_ENV+=" -v $DECODE_CODES:/codes:ro -e VLLM_ML5_DENSE_DECODE_CODES=/codes"
# 0127 and 0128: a prompt gives the same bits on every read. REPEATABLE=0 switches off what they change for prompts; the fixed order in zero_skip.cu stays.
FAST_ENV+=" -e VLLM_ML5_REPEATABLE_EXPERTS=${REPEATABLE:-1} -e VLLM_ML5_ORDER_PICKS=${REPEATABLE:-1}"
FAST_ENV+=" -e VLLM_ML5_ZERO_SKIP_ROWS=${ZERO_SKIP_ROWS:-48} -e VLLM_ML5_GDP_B12X_CHECKPOINT=${SAVE_STATE_IN_PASS:-1}"
# 0132: prompts rebuild only the experts they use; up to SHORT_PROMPT_ROWS rows they skip the rebuild. USED_ONLY=0 or SHORT_PROMPT_ROWS=0 switches one off.
FAST_ENV+=" -e VLLM_ML5_USED_ONLY=${USED_ONLY:-1} -e VLLM_ML5_CHUNK_ROWS=${SHORT_PROMPT_ROWS:-48}"
# 0137: scores and draft picks over RoCE instead of NCCL; off by itself on a ring. ROCE_GATHER=0 switches it off.
FAST_ENV+=" -e VLLM_ALLGATHER_B12X_ROCE=${ROCE_GATHER:-1} -e HUMMING_CACHE_DIR=/cache/humming"
# 0138: prompts read the experts' column layout directly; layers with fewer live channels than TRIM_EXTRA get a packed extra copy. It needs REPEATABLE and ZERO_SKIP_ROWS,
# so it goes off with them. DIRECT_PROMPT=0 switches it off (then set SHORT_PROMPT_ROWS=240, as in s21); TRIM_EXTRA=0 saves about 1.8 GiB a Spark.
DIRECT_PROMPT=${DIRECT_PROMPT:-1}
if [ "${REPEATABLE:-1}" != 1 ] || [ "${ZERO_SKIP_ROWS:-48}" -eq 0 ]; then DIRECT_PROMPT=0; fi
if [ "$DIRECT_PROMPT" = 1 ]; then FAST_ENV+=" -e VLLM_ML5_DIRECT_PROMPT=1 -e VLLM_ML5_PROMPT_BLOCK=128 -e VLLM_ML5_TRIM_EXTRA=${TRIM_EXTRA:-0.51}"; fi
# 0134 and 0135: from SHARE_ROWS rows, each Spark reads a quarter of the prompt's rows; the experts start while the Sparks add up the layer before them. 0 switches one off.
FAST_ENV+=" -e VLLM_ML5_SP_ROWS=${SHARE_ROWS:-512} -e VLLM_ML5_EXPERTS_EARLY=${EXPERTS_EARLY:-1} -e VLLM_ML5_EXPERTS_EARLY_ROWS=1000000"
# 0139: in shared-out prompts, each Spark takes its own rows through sparse attention (1.1 GiB a Spark). It needs SHARE_ROWS. ROW_ATTENTION=0 switches it off.
[ "${SHARE_ROWS:-512}" -eq 0 ] || FAST_ENV+=" -e VLLM_ML5_ROW_ATTENTION=${ROW_ATTENTION:-1}"
# 0140: one kernel for the experts in steps of up to 48 rows (about 0.6 GiB or more a Spark). It needs ZERO_SKIP_ROWS. ONE_KERNEL=0 switches it off.
[ "${ZERO_SKIP_ROWS:-48}" -eq 0 ] || FAST_ENV+=" -e VLLM_ML5_ONE_KERNEL=${ONE_KERNEL:-1}"
# 0141: guesses are picked from 65,536 tokens instead of 262,144 in steps of up to DRAFT_WORDS rows (one to four users). DRAFT_WORDS=0 switches it off.
if [ "${DRAFT_WORDS:-4}" -gt 0 ]; then
  FAST_ENV+=" -e VLLM_ML5_DRAFT_WORDS=/opt/spark-m5f/draft-words.bin -e VLLM_ML5_DRAFT_WORDS_BITS=4 -e VLLM_ML5_DRAFT_WORDS_MAX_M=${DRAFT_WORDS:-4} -e VLLM_ML5_MTP_DRAFT_LMHEAD_BITS=0"
fi
# 0142: in prompt steps the recurrent layers take their input already rounded to 8 bits, so their faster kernel can be used. FP8_INPUT=0 switches it off.
FAST_ENV+=" -e VLLM_ML5_FP8_INPUT=${FP8_INPUT:-1}"
# 0143: in shared-out prompts, each Spark takes its own rows through the shared experts (3.2 to 3.6 GiB a Spark, hence KV_GIB 12). It needs SHARE_ROWS. FFN_ROWS=0 switches it off.
[ "${SHARE_ROWS:-512}" -eq 0 ] || FAST_ENV+=" -e VLLM_ML5_FFN_ROWS=${FFN_ROWS:-1}"
[ "$COPY_DRAFTS" -eq 0 ] || FAST_ENV+=" -e VLLM_ML5_COPY_DRAFTS=$COPY_DRAFTS -e VLLM_ML5_COPY_MATCH=${COPY_MATCH:-16}"
# 0129 and 0130, for tool calls and JSON output; 0 switches one off.
FAST_ENV+=" -e VLLM_GRAMMAR_MAX_BLANKS=${MAX_BLANKS:-16} -e VLLM_QUOTE_TWINS=${QUOTE_TWINS:-0.01}"
# Mistral recommends temperature 1.0, top_p 1.0 and min_p 0.005. This is the default for requests that do not set min_p themselves.
export EXTRA_ARGS="--override-generation-config.min_p ${MIN_P:-0.005} ${EXTRA_ARGS:-}"
export EXTRA_ENV="$FAST_ENV ${EXTRA_ENV:-}"

"$HERE/serve.sh" start
