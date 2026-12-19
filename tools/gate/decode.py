#!/usr/bin/env python3
"""Decode-path check: log-probabilities produced during real greedy generation.

Collect (the same command for the reference configuration and for every candidate):

    python3 decode.py <base url> <api key file> <out.jsonl> --from <ref.jsonl> [--parallel 4]

Compare:

    python3 decode.py --compare <ref-dec.jsonl> <cand-dec.jsonl> [--threshold 1.0] [--json out.json]

Why: capture.py scores a whole sequence in one call, which runs the engine's prefill path
(hundreds of rows per forward pass). Settings that change only the decode path (1 to 4 rows
per step) are invisible to it. Here nothing is teacher-forced: each configuration generates.

Collect takes the prompt token ids stored by capture.py (the rendered chat template, without
the continuation) from any capture file, and asks /v1/completions for a greedy continuation
(temperature 0, the reference capture's max_tokens unless --max-tokens is given) with
logprobs=20 and return_tokens_as_token_ids. Per prompt it stores the generated ids and, for
each generated position, the chosen token's log-probability and the top 20 by token id.

Compare walks both generated sequences from the start. Position i is comparable while every
earlier generated token is the same in both files, so it uses positions 0..d, where d is the
first position whose chosen tokens differ (at d both engines still saw the same context), or
every position when the sequences match. Over those positions it computes what compare.py
computes, with the same code: NLL change of the reference's chosen token (a token missing
from the candidate's top 20 is given the candidate's 20th log-probability; how often that
happens is reported), perplexity change, top-1 agreement, KL over the reference's top 20 plus
a rest bucket, and a 95% bootstrap interval resampling prompts within each category. It also
reports the share of prompts whose whole continuation matched and the common-prefix lengths.

Exit codes as compare.py: 0 pass, 1 fail, 2 inconclusive. Files collected from different
prompt sets, or from captures with different prompt token ids, are refused.

Resumable: records are appended one prompt per line, and a re-run skips ids already done.
"""
import argparse
import json
import math
import statistics
import sys
import time

import compare
import gatelib

TOOL = "gate-decode"


def token_id(token) -> int:
    if isinstance(token, str) and token.startswith("token_id:"):
        return int(token.split(":", 1)[1])
    return int(token)


def generate(args, key: str, prompt_ids: list[int]) -> dict:
    body = {"model": args.model, "prompt": prompt_ids, "max_tokens": args.max_tokens, "temperature": 0,
            "logprobs": args.top, "return_tokens_as_token_ids": True}
    choice = gatelib.post(args.url, "/v1/completions", body, key)["choices"][0]
    lp = choice.get("logprobs") or {}
    tokens, chosen, tops = lp.get("tokens") or [], lp.get("token_logprobs") or [], lp.get("top_logprobs") or []
    if not tokens:
        raise RuntimeError("empty continuation")
    if not len(tokens) == len(chosen) == len(tops):
        raise RuntimeError(f"logprobs lengths differ: {len(tokens)} tokens, {len(chosen)} logprobs, "
                           f"{len(tops)} top lists")
    gen_ids, positions = [], []
    for i, (tok, tok_lp, top) in enumerate(zip(tokens, chosen, tops)):
        if tok_lp is None or not top:
            raise RuntimeError(f"no log-probabilities at generated position {i}")
        tid = token_id(tok)
        # vLLM returns up to logprobs + 1 entries: the chosen token first, then the top ones by rank
        alts = sorted(((token_id(t), v) for t, v in top.items()), key=lambda a: (-a[1], a[0]))[:args.top]
        rank = next((r + 1 for r, (t, _) in enumerate(alts) if t == tid), None)
        gen_ids.append(tid)
        positions.append([tid, round(tok_lp, 5), rank, [[t, round(v, 5)] for t, v in alts]])
    return {"gen_ids": gen_ids, "finish": choice.get("finish_reason") or "", "positions": positions}


def prompt_set_sha(refs: dict) -> str:
    """Hash of every prompt id with its prompt token ids, over the whole capture file."""
    return gatelib.ids_sha([f"{i}={gatelib.ids_sha(refs[i]['prompt_ids'])}" for i in sorted(refs)])


def collect(args) -> None:
    key = gatelib.read_key(args.key_file)
    ref_meta, refs = gatelib.load_jsonl(args.source)
    if ref_meta.get("tool") != "gate-capture":
        sys.exit(f"{args.source} is not a capture from capture.py")
    if args.max_tokens is None:
        args.max_tokens = ref_meta.get("max_tokens") or 256
    items = sorted(refs.values(), key=lambda r: r["id"])
    if args.limit:
        items = items[:args.limit]
    meta = {"tool": TOOL, "mode": "collect", "source_sha256": ref_meta.get("source_sha256"),
            "prompt_ids_sha": prompt_set_sha(refs), "reference_label": ref_meta.get("label", ""),
            "model": args.model, "top": args.top, "max_tokens": args.max_tokens, "label": args.label,
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    old_meta, done = gatelib.load_jsonl(args.out)
    for field in ("prompt_ids_sha", "top", "max_tokens"):
        if old_meta and old_meta.get(field) != meta[field]:
            sys.exit(f"{args.out} was started with a different {field} "
                     f"({old_meta.get(field)!r} vs {meta[field]!r}); use a new output file")
    todo = [item for item in items if item["id"] not in done]
    print(f"collect: {len(items)} prompts, {len(items) - len(todo)} already done, {len(todo)} to go, "
          f"{args.parallel} in parallel, max_tokens {args.max_tokens}", flush=True)
    writer = gatelib.JsonlWriter(args.out, meta)

    def work(item: dict) -> dict:
        out = generate(args, key, item["prompt_ids"])
        return {"id": item["id"], "category": item["category"], "prompt_seq": gatelib.ids_sha(item["prompt_ids"]),
                **out}

    failed = gatelib.run_parallel(todo, work, writer, args.parallel, "collect")
    writer.close()
    if failed:
        sys.exit(f"{failed} prompts failed; run the same command again to retry them")
    print(f"done: {args.out}")


def common_prefix(ref: dict, cand: dict) -> tuple[int, int]:
    """(identical leading tokens, positions usable). Usable = up to and including the first difference."""
    r, c = ref["gen_ids"], cand["gen_ids"]
    n = min(len(r), len(c))
    d = next((i for i in range(n) if r[i] != c[i]), n)
    return d, min(d + 1, n)


def prompt_unit(ref: dict, cand: dict) -> dict:
    same, used = common_prefix(ref, cand)
    unit = {"id": ref["id"], "category": ref["category"], "n": 0, "dnll": 0.0, "agree": 0, "kl": 0.0,
            "maxd": 0.0, "prefix": same, "used": used, "identical": ref["gen_ids"] == cand["gen_ids"],
            "outside": 0}
    for r, c in zip(ref["positions"][:used], cand["positions"][:used]):
        # score the reference's chosen token under the candidate, even where the candidate chose another
        c_map = {tok: lp for tok, lp in c[3]}
        c_map.setdefault(c[0], c[1])
        if r[0] in c_map:
            c_lp = c_map[r[0]]
        else:
            c_lp = min(c_map.values())
            unit["outside"] += 1
        d, a, k = compare.position_stats(r, [r[0], c_lp, None, c[3]])
        unit["n"] += 1
        unit["dnll"] += d
        unit["agree"] += a
        unit["kl"] += k
        unit["maxd"] = max(unit["maxd"], abs(d))
    return unit


def extra(units: list) -> dict:
    prefixes = [u["prefix"] for u in units]
    n = sum(u["n"] for u in units)
    return {"identical_pct": 100 * sum(u["identical"] for u in units) / len(units) if units else 0.0,
            "prefix_mean": statistics.fmean(prefixes) if prefixes else 0.0,
            "prefix_median": statistics.median(prefixes) if prefixes else 0.0,
            "outside_top": sum(u["outside"] for u in units),
            "outside_top_pct": 100 * sum(u["outside"] for u in units) / n if n else 0.0}


def run_compare(args) -> int:
    ref_path, cand_path = args.compare
    ref_meta, refs = gatelib.load_jsonl(ref_path)
    cand_meta, cands = gatelib.load_jsonl(cand_path)
    if ref_meta.get("tool") != TOOL or cand_meta.get("tool") != TOOL:
        sys.exit("both files must be collected with decode.py")
    for field, what in (("source_sha256", "prompt sets"), ("prompt_ids_sha", "reference captures (prompt token ids)"),
                        ("top", "top-k settings"), ("max_tokens", "max_tokens settings")):
        if ref_meta.get(field) != cand_meta.get(field):
            sys.exit(f"the two files come from different {what}: {ref_meta.get(field)!r} vs {cand_meta.get(field)!r}")
    missing = sorted(set(refs) - set(cands))
    mismatched = sorted(i for i in refs if i in cands and refs[i]["prompt_seq"] != cands[i]["prompt_seq"])
    if mismatched:
        sys.exit(f"{len(mismatched)} prompts have different prompt token ids, e.g. {mismatched[:5]}")

    units = [prompt_unit(refs[i], cands[i]) for i in sorted(refs) if i in cands]
    groups = {}
    for u in units:
        groups.setdefault(u["category"], []).append(u)
    result = {"reference": ref_path, "candidate": cand_path, "reference_label": ref_meta.get("label", ""),
              "candidate_label": cand_meta.get("label", ""), "missing": missing, "categories": {}}
    for category in sorted(groups):
        result["categories"][category] = {**compare.summarise(groups[category], {category: groups[category]},
                                                              args.reps), **extra(groups[category])}
    result["categories"]["ALL"] = {**compare.summarise(units, groups, args.reps), **extra(units)}

    print(f"reference {ref_meta.get('label') or ref_path}  candidate {cand_meta.get('label') or cand_path}")
    print("generated positions up to and including the first divergence (decode path, not teacher-forced):")
    for category, s in result["categories"].items():
        print(compare.line(category, s))
    print(f"{'':14s} {'':8s} identical continuations  common prefix mean  median  ref token outside cand top-{ref_meta['top']}")
    for category, s in result["categories"].items():
        print(f"{category:14s} {s['identical_pct']:30.1f}% {s['prefix_mean']:19.1f} {s['prefix_median']:7.1f} "
              f"{s['outside_top']:8d} ({s['outside_top_pct']:.2f}%)")

    overall = result["categories"]["ALL"]
    if not overall.get("positions"):
        print("VERDICT INCONCLUSIVE: no comparable positions")
        verdict, code = "INCONCLUSIVE: no comparable positions", 2
    else:
        verdict, code, summary = compare.decide(overall, args.threshold, missing, args.allow_missing)
        print(summary)
    result.update(verdict=verdict, exit_code=code, threshold_pct=args.threshold)
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(result, handle, indent=1)
    return code


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("args", nargs="*", help="<base url> <api key file> <out.jsonl>")
    parser.add_argument("--from", dest="source", metavar="REF.jsonl",
                        help="capture.py file whose prompt token ids are continued")
    parser.add_argument("--compare", nargs=2, metavar=("REF", "CAND"))
    parser.add_argument("--threshold", "--max-ppl-rise", type=float, default=1.0,
                        help="threshold, percent perplexity rise (default 1.0)")
    parser.add_argument("--reps", type=int, default=2000, help="bootstrap resamples (default 2000)")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--json", help="also write the summary here")
    parser.add_argument("--model", default=gatelib.DEFAULT_MODEL)
    parser.add_argument("--parallel", type=int, default=4, help="requests in flight (default 4)")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="default: the reference capture's max_tokens, else 256")
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--limit", type=int, default=0, help="only the first N prompts (for a quick try)")
    parser.add_argument("--label", default="", help="free text stored in the output, e.g. the image name")
    args = parser.parse_args()
    if args.compare:
        sys.exit(run_compare(args))
    if len(args.args) != 3 or not args.source:
        parser.error("collect needs <base url> <api key file> <out.jsonl> --from <ref.jsonl>")
    args.url, args.key_file, args.out = args.args
    args.url = args.url.rstrip("/")
    collect(args)


if __name__ == "__main__":
    main()
