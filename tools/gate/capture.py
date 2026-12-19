#!/usr/bin/env python3
"""Teacher-forced log-probabilities over the gate prompt set (tools/gate/prompts.jsonl).

Reference mode (generates, then scores):

    python3 capture.py <base url> <api key file> <ref.jsonl> [--parallel 4]

Candidate mode (scores the reference's token sequences under another configuration):

    python3 capture.py <base url> <api key file> <cand.jsonl> --candidate <ref.jsonl>

Method, extending tools/logprob_capture.py:

1. Reference mode only: the prompt's messages (and tools) go to /tokenize, which renders the
   server's own chat template and returns the prompt token ids. /v1/completions then
   continues those ids greedily (temperature 0, up to --max-tokens), with
   return_tokens_as_token_ids so the continuation comes back as ids, not text.
2. Both modes: /v1/completions scores prompt + continuation as one token-id prompt with
   max_tokens=1 and prompt_logprobs=20, exactly the call logprob_capture.py makes. The
   engine returns, for every position, the log-probability and rank of the token that is
   there plus the top 20 alternatives. No sampling is involved.

Both files therefore hold the same measurement (step 2) on the same token ids, which
compare.py checks position by position. Generation-time log-probabilities are not used:
they come from a different code path and would not be comparable with the scoring call.

Resumable: records are appended one prompt per line, and a re-run skips ids already done.
"""
import argparse
import os
import sys
import time

import gatelib

HERE = os.path.dirname(os.path.abspath(__file__))


def tokenize(args, key: str, prompt: dict) -> list[int]:
    body = {"model": args.model, "messages": prompt["messages"], "add_generation_prompt": True}
    if prompt.get("tools"):
        body["tools"] = prompt["tools"]
    body.update(args.tokenize_extra)
    reply = gatelib.post(args.url, "/tokenize", body, key)
    return [int(t) for t in reply["tokens"]]


def generate(args, key: str, prompt_ids: list[int]) -> tuple[list[int], str]:
    body = {"model": args.model, "prompt": prompt_ids, "max_tokens": args.max_tokens,
            "temperature": 0, "logprobs": 1, "return_tokens_as_token_ids": True}
    choice = gatelib.post(args.url, "/v1/completions", body, key)["choices"][0]
    tokens = choice["logprobs"]["tokens"]
    ids = [int(t.split(":", 1)[1]) if isinstance(t, str) and t.startswith("token_id:") else int(t)
           for t in tokens]
    return ids, choice.get("finish_reason") or ""


def score(args, key: str, ids: list[int], start: int) -> list:
    """prompt_logprobs for positions 1..len(ids)-1, as [id, logprob, rank, [[alt id, logprob], ...]]."""
    body = {"model": args.model, "prompt": ids, "max_tokens": 1, "temperature": 0,
            "prompt_logprobs": args.top}
    positions = gatelib.post(args.url, "/v1/completions", body, key)["choices"][0]["prompt_logprobs"]
    if len(positions) != len(ids):
        raise RuntimeError(f"engine returned {len(positions)} positions for {len(ids)} tokens")
    out = []
    for i in range(start, len(ids)):
        entry = positions[i]
        if entry is None:
            raise RuntimeError(f"no log-probabilities at position {i}")
        actual = entry.get(str(ids[i]))
        if actual is None:
            raise RuntimeError(f"position {i}: the token there ({ids[i]}) is missing from the reply")
        alts = sorted(((int(tok), v["logprob"], v["rank"]) for tok, v in entry.items()
                       if v.get("rank") is not None and v["rank"] <= args.top), key=lambda a: a[2])
        out.append([ids[i], round(actual["logprob"], 5), actual.get("rank"),
                    [[tok, round(lp, 5)] for tok, lp, _ in alts]])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("url")
    parser.add_argument("key_file")
    parser.add_argument("out")
    parser.add_argument("--candidate", metavar="REF.jsonl",
                        help="candidate mode: score the token sequences recorded in this file (a reference "
                             "capture, or any capture made from one)")
    parser.add_argument("--prompts", default=os.path.join(HERE, "prompts.jsonl"))
    parser.add_argument("--model", default=gatelib.DEFAULT_MODEL)
    parser.add_argument("--parallel", type=int, default=4, help="requests in flight (default 4)")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0, help="only the first N prompts (for a quick try)")
    parser.add_argument("--label", default="", help="free text stored in the output, e.g. the image name")
    parser.add_argument("--tokenize-extra", default="{}",
                        help="JSON object merged into the /tokenize body (reference mode)")
    args = parser.parse_args()
    args.url = args.url.rstrip("/")
    args.tokenize_extra = gatelib.json.loads(args.tokenize_extra)
    key = gatelib.read_key(args.key_file)

    if args.candidate:
        ref_meta, refs = gatelib.load_jsonl(args.candidate)
        if ref_meta.get("tool") != "gate-capture":
            sys.exit(f"{args.candidate} is not a capture from this tool")
        items = sorted(refs.values(), key=lambda r: r["id"])
        meta = {"tool": "gate-capture", "mode": "candidate", "source_sha256": ref_meta.get("source_sha256"),
                "reference_label": ref_meta.get("label", ""), "model": args.model, "top": ref_meta["top"],
                "label": args.label, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        args.top = ref_meta["top"]
    else:
        prompts = [gatelib.json.loads(line) for line in open(args.prompts, encoding="utf-8") if line.strip()]
        items = prompts[:args.limit] if args.limit else prompts
        meta = {"tool": "gate-capture", "mode": "reference", "source_sha256": gatelib.file_sha256(args.prompts),
                "model": args.model, "top": args.top, "max_tokens": args.max_tokens, "label": args.label,
                "tokenize_extra": args.tokenize_extra,
                "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    _, done = gatelib.load_jsonl(args.out)
    todo = [item for item in items if item["id"] not in done]
    print(f"{meta['mode']}: {len(items)} prompts, {len(items) - len(todo)} already done, "
          f"{len(todo)} to go, {args.parallel} in parallel", flush=True)
    writer = gatelib.JsonlWriter(args.out, meta)

    def work(item: dict) -> dict:
        if args.candidate:
            prompt_ids, gen_ids, finish = item["prompt_ids"], item["gen_ids"], item["finish"]
        else:
            prompt_ids = tokenize(args, key, item)
            gen_ids, finish = generate(args, key, prompt_ids)
            if not gen_ids:
                raise RuntimeError("empty continuation")
        ids = prompt_ids + gen_ids
        scored = score(args, key, ids, 1)
        cut = len(prompt_ids) - 1  # scored[k] is position k + 1
        return {"id": item["id"], "category": item["category"], "seq": gatelib.ids_sha(ids),
                "prompt_ids": prompt_ids, "gen_ids": gen_ids, "finish": finish,
                "prompt_positions": scored[:cut], "positions": scored[cut:]}

    failed = gatelib.run_parallel(todo, work, writer, args.parallel, meta["mode"])
    writer.close()
    if failed:
        sys.exit(f"{failed} prompts failed; run the same command again to retry them")
    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
