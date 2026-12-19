#!/usr/bin/env python3
"""Compare a candidate capture with a reference capture (both from tools/gate/capture.py).

    python3 compare.py <ref.jsonl> <cand.jsonl> [--max-ppl-rise 1.0] [--json summary.json]

Per category and overall, over the reference's generated continuations:

- positions scored;
- mean NLL change, candidate minus reference, in nats per token (positive = candidate worse);
- the implied perplexity change, 100 * (exp(mean NLL change) - 1) percent;
- top-1 agreement: the two configurations put the same token first;
- mean KL(reference || candidate) over the reference's top 20 plus one bucket for the rest
  of the vocabulary. A token missing from the candidate's top 20 is given the candidate's
  20th log-probability, which overstates its probability, so this is an approximate lower
  bound on the full KL;
- a 95% bootstrap interval on the NLL change, resampling prompts (within each category for
  the overall row), never single tokens: tokens within one prompt are correlated.

The verdict uses the overall interval against the threshold: PASS (exit 0) when its upper
end is at or below the threshold, FAIL (exit 1) when its lower end is above it,
INCONCLUSIVE (exit 2) when it straddles it. Missing prompts make the result inconclusive
unless --allow-missing is given.

The first file is normally the reference capture; it may also be a candidate-mode capture of
the reference configuration (for example one re-scored at --parallel 1), since both hold the
same token sequences.

The prompt text itself (human-written, scored teacher-forced in the same call) is reported
on a second line as a cross-check; it is not part of the verdict.
"""
import argparse
import json
import math
import sys

import gatelib


def position_stats(r: list, c: list) -> tuple[float, int, float]:
    """(NLL change, top-1 agreement, KL) for one position."""
    r_id, r_lp, _, r_alts = r
    c_id, c_lp, _, c_alts = c
    dnll = r_lp - c_lp
    agree = int(bool(r_alts) and bool(c_alts) and r_alts[0][0] == c_alts[0][0])
    c_map = {tok: lp for tok, lp in c_alts}
    c_map.setdefault(c_id, c_lp)
    floor = min(c_map.values())
    kl = 0.0
    p_r_sum = p_c_sum = 0.0
    for tok, lp_r in r_alts:
        lp_c = c_map.get(tok, floor)
        p_r = math.exp(lp_r)
        p_r_sum += p_r
        p_c_sum += math.exp(lp_c)
        kl += p_r * (lp_r - lp_c)
    rest_r = max(1.0 - p_r_sum, 1e-12)
    rest_c = max(1.0 - p_c_sum, 1e-12)
    if rest_r > 1e-9:
        kl += rest_r * math.log(rest_r / rest_c)
    return dnll, agree, max(kl, 0.0)


def prompt_unit(ref: dict, cand: dict, field: str) -> dict:
    n = agree = 0
    dnll = kl = maxd = 0.0
    for r, c in zip(ref[field], cand[field]):
        if r[0] != c[0]:
            raise ValueError(f"{ref['id']}: token ids differ at a {field} position")
        d, a, k = position_stats(r, c)
        n += 1
        dnll += d
        agree += a
        kl += k
        maxd = max(maxd, abs(d))
    return {"id": ref["id"], "category": ref["category"], "n": n, "dnll": dnll, "agree": agree, "kl": kl,
            "maxd": maxd}


def mean_dnll(units: list) -> float:
    n = sum(u["n"] for u in units)
    return sum(u["dnll"] for u in units) / n if n else 0.0


def summarise(units: list, groups: dict, reps: int) -> dict:
    n = sum(u["n"] for u in units)
    if not n:
        return {"prompts": len(units), "positions": 0}
    m = mean_dnll(units)
    lo, hi = gatelib.bootstrap_ci(groups, mean_dnll, reps=reps)
    return {"prompts": len(units), "positions": n, "dnll": m, "ppl_pct": 100 * math.expm1(m),
            "ci": [lo, hi], "ci_ppl_pct": [100 * math.expm1(lo), 100 * math.expm1(hi)],
            "top1_agree_pct": 100 * sum(u["agree"] for u in units) / n,
            "kl": sum(u["kl"] for u in units) / n, "max_abs_dlogprob": max(u["maxd"] for u in units)}


def line(name: str, s: dict) -> str:
    if not s.get("positions"):
        return f"{name:14s} prompts {s['prompts']:4d}  positions      0"
    return (f"{name:14s} prompts {s['prompts']:4d}  positions {s['positions']:7d}  "
            f"NLL change {s['dnll']:+.5f} [{s['ci'][0]:+.5f}, {s['ci'][1]:+.5f}]  "
            f"ppl {s['ppl_pct']:+.3f}% [{s['ci_ppl_pct'][0]:+.3f}, {s['ci_ppl_pct'][1]:+.3f}]  "
            f"top-1 {s['top1_agree_pct']:6.2f}%  KL {s['kl']:.6f}  max|d| {s['max_abs_dlogprob']:.3f}")


def decide(overall: dict, max_ppl_rise: float, missing: list, allow_missing: bool) -> tuple[str, int, str]:
    """(verdict, exit code, summary line) from the overall row's interval against the threshold."""
    limit = math.log1p(max_ppl_rise / 100)
    lo, hi = overall["ci"]
    if missing and not allow_missing:
        verdict, code = f"INCONCLUSIVE: {len(missing)} prompts missing from the candidate", 2
    elif hi <= limit:
        verdict, code = "PASS", 0
    elif lo > limit:
        verdict, code = "FAIL", 1
    else:
        verdict, code = "INCONCLUSIVE: the interval straddles the threshold", 2
    if missing and allow_missing:
        verdict += f" ({len(missing)} prompts missing, ignored)"
    summary = (f"VERDICT {verdict}  perplexity change {overall['ppl_pct']:+.3f}% "
               f"(95% CI {overall['ci_ppl_pct'][0]:+.3f}% to {overall['ci_ppl_pct'][1]:+.3f}%), "
               f"threshold +{max_ppl_rise:.2f}% ({limit:.5f} nats/token)")
    return verdict, code, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--max-ppl-rise", type=float, default=1.0,
                        help="threshold, percent perplexity rise (default 1.0)")
    parser.add_argument("--reps", type=int, default=2000, help="bootstrap resamples (default 2000)")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--json", help="also write the summary here")
    args = parser.parse_args()

    ref_meta, refs = gatelib.load_jsonl(args.reference)
    cand_meta, cands = gatelib.load_jsonl(args.candidate)
    if ref_meta.get("tool") != "gate-capture" or cand_meta.get("tool") != "gate-capture":
        sys.exit("both files must be captures from tools/gate/capture.py")
    if cand_meta.get("source_sha256") != ref_meta.get("source_sha256"):
        sys.exit("the two files come from different prompt sets")
    missing = sorted(set(refs) - set(cands))
    mismatched = sorted(i for i in refs if i in cands and refs[i]["seq"] != cands[i]["seq"])
    if mismatched:
        sys.exit(f"{len(mismatched)} prompts were scored on different token sequences, e.g. {mismatched[:5]}; "
                 "the candidate must be captured with --candidate <this reference>")

    result = {"reference": args.reference, "candidate": args.candidate,
              "reference_label": ref_meta.get("label", ""), "candidate_label": cand_meta.get("label", ""),
              "missing": missing, "categories": {}, "written": {}}
    for field, key in (("positions", "categories"), ("prompt_positions", "written")):
        units = [prompt_unit(refs[i], cands[i], field) for i in sorted(refs) if i in cands]
        groups = {}
        for u in units:
            groups.setdefault(u["category"], []).append(u)
        for category in sorted(groups):
            result[key][category] = summarise(groups[category], {category: groups[category]}, args.reps)
        result[key]["ALL"] = summarise(units, groups, args.reps)

    print(f"reference {ref_meta.get('label') or args.reference}  candidate {cand_meta.get('label') or args.candidate}")
    print("generated continuation (teacher-forced on the reference's own output):")
    for category, s in result["categories"].items():
        print(line(category, s))
    print("prompt text (cross-check, not in the verdict):")
    print(line("ALL", result["written"]["ALL"]))

    overall = result["categories"]["ALL"]
    verdict, code, summary = decide(overall, args.max_ppl_rise, missing, args.allow_missing)
    print(summary)
    result.update(verdict=verdict, exit_code=code, threshold_pct=args.max_ppl_rise)
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(result, handle, indent=1)
    sys.exit(code)


if __name__ == "__main__":
    main()
