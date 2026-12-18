#!/usr/bin/env python3
"""Compare two captures from tools/logprob_capture.py.

    python3 logprob_compare.py <baseline.json> <candidate.json>

Per prompt and overall: positions compared, top-1 agreement, the change in
negative log-likelihood of the actual text (nats per token, candidate minus
baseline), and a KL divergence estimated over the baseline's top 20 candidates
(tokens the candidate did not return in its own top 20 are skipped, so this
is a lower bound).
"""
import json
import math
import sys


def top1(position: dict) -> str:
    return min(position, key=lambda tok: position[tok][1])


def actual(position: dict) -> float:
    # The actual next token is the first key the engine returns.
    return next(iter(position.values()))[0]


def main() -> None:
    base, cand = (json.load(open(p)) for p in sys.argv[1:3])
    total = {"n": 0, "agree": 0, "dnll": 0.0, "kl": 0.0, "maxd": 0.0}
    for name in base:
        n = agree = 0
        dnll = kl = maxd = 0.0
        for b, c in zip(base[name], cand[name]):
            if b is None or c is None:
                continue
            n += 1
            agree += top1(b) == top1(c)
            d = actual(c) - actual(b)
            dnll -= d
            maxd = max(maxd, abs(d))
            kl += sum(math.exp(b[t][0]) * (b[t][0] - c[t][0]) for t in b if t in c)
        print(f"{name:10s} positions {n:4d}  top-1 agree {100 * agree / n:6.2f}%  "
              f"NLL change {dnll / n:+.5f}  KL(top-20) {kl / n:.6f}  max |d logprob| {maxd:.4f}")
        for key, value in (("n", n), ("agree", agree), ("dnll", dnll), ("kl", kl)):
            total[key] += value
        total["maxd"] = max(total["maxd"], maxd)
    n = total["n"]
    print(f"{'ALL':10s} positions {n:4d}  top-1 agree {100 * total['agree'] / n:6.2f}%  "
          f"NLL change {total['dnll'] / n:+.5f}  KL(top-20) {total['kl'] / n:.6f}  max |d logprob| {total['maxd']:.4f}")


if __name__ == "__main__":
    main()
