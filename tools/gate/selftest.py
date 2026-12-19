#!/usr/bin/env python3
"""End-to-end self-test of the gate tools against a local mock endpoint.

    python3 selftest.py [--keep DIR] [--no-coding]

Starts three tiny mocks of the OpenAI-compatible vLLM endpoint on 127.0.0.1 (standard library
http.server): one deterministic, two with the same behaviour plus a perturbation (small or
large noise on the logits, malformed tool calls in some replies, broken code in some
answers). Then runs the real command lines:

- capture.py reference mode on the clean mock, candidate mode on all three, and a second
  candidate run on the clean mock interrupted half-way and resumed;
- compare.py: the clean candidate must PASS (exit 0), a slightly perturbed one (well under
  1%) must PASS, the strongly perturbed one must FAIL (exit 1),
  and a threshold set at the perturbed point estimate must be INCONCLUSIVE (exit 2);
- decode.py collect on all three mocks (plus an interrupted and resumed run) and --compare:
  clean must be exactly 0 with every continuation identical, slightly perturbed must PASS,
  strongly perturbed must FAIL, and files from another prompt set must be refused;
- toolcalls.py on both mocks and --compare: clean vs clean exit 0, perturbed exit 1;
- coding.py (when docker and the python image are present): collect, run in the sandbox,
  compare: clean exit 0, perturbed exit 1; and the sandbox must refuse to run without
  --sandbox.

It also checks that the API key never appears in any output file. Nothing leaves 127.0.0.1.
"""
import argparse
import http.server
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coding  # noqa: E402
import toolcalls  # noqa: E402

VOCAB = 64
BOS, EOS = 1, 2
KEY = "selftest-key-7f3a9c"


def word_ids(text: str) -> list[int]:
    return [3 + zlib.crc32(w.encode()) % (VOCAB - 3) for w in text.split()]


def logprobs_at(context: list[int], perturb: float) -> list[float]:
    """Deterministic fake next-token distribution over VOCAB given the last three tokens."""
    seed = zlib.crc32(",".join(map(str, context[-3:])).encode())
    rng = random.Random(seed)
    logits = [2.5 * rng.gauss(0, 1) for _ in range(VOCAB)]
    logits[EOS] = -50.0  # never stop early: every continuation runs to max_tokens
    if perturb:
        noise = random.Random(seed ^ 0x5F3759DF)
        logits = [x + perturb * noise.gauss(0, 1) for x in logits]
    top = max(logits)
    z = top + math.log(sum(math.exp(x - top) for x in logits))
    return [x - z for x in logits]


def ranked(lps: list[float]) -> list[int]:
    return sorted(range(VOCAB), key=lambda t: (-lps[t], t))


class Mock(http.server.BaseHTTPRequestHandler):
    perturb = 0.0
    tool_cases: dict = {}
    code_tasks: dict = {}

    def log_message(self, *args):
        pass

    def reply(self, code: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers.get("Authorization") != "Bearer " + KEY:
            return self.reply(401, {"error": "bad key"})
        route = {"/tokenize": self.tokenize, "/v1/completions": self.completions,
                 "/v1/chat/completions": self.chat}.get(self.path)
        if route is None:
            return self.reply(404, {"error": self.path})
        self.reply(200, route(body))

    def tokenize(self, body):
        text = " ".join(m["content"] for m in body["messages"])
        if body.get("tools"):
            text = " ".join(t["function"]["name"] for t in body["tools"]) + " " + text
        ids = [BOS] + word_ids(text)[-60:]
        return {"count": len(ids), "max_model_len": 4096, "tokens": ids}

    def completions(self, body):
        ids = list(body["prompt"])
        if body.get("prompt_logprobs") is not None:
            k = body["prompt_logprobs"]
            out = [None]
            for i in range(1, len(ids)):
                lps = logprobs_at(ids[:i], self.perturb)
                order = ranked(lps)
                entry = {str(ids[i]): {"logprob": lps[ids[i]], "rank": order.index(ids[i]) + 1,
                                       "decoded_token": f"<{ids[i]}>"}}
                for r, t in enumerate(order[:k]):
                    entry.setdefault(str(t), {"logprob": lps[t], "rank": r + 1, "decoded_token": f"<{t}>"})
                out.append(entry)
            return {"choices": [{"index": 0, "text": "x", "finish_reason": "length", "prompt_logprobs": out}]}
        # greedy generation; logprobs shaped like vLLM's CompletionLogProbs: per position the chosen
        # token first, then the top k by rank, at most k + 1 entries, keyed "token_id:N"
        as_ids = body.get("return_tokens_as_token_ids")
        name = (lambda t: f"token_id:{t}") if as_ids else (lambda t: f"<{t}>")
        k = body.get("logprobs") or 0
        gen, chosen, tops = [], [], []
        for _ in range(body["max_tokens"]):
            lps = logprobs_at(ids + gen, self.perturb)
            t = ranked(lps)[0]
            gen.append(t)
            chosen.append(lps[t])
            top = {name(t): lps[t]}
            for alt in ranked(lps)[:k]:
                top.setdefault(name(alt), lps[alt])
            tops.append(dict(list(top.items())[:k + 1]))
        logprobs = {"tokens": [name(t) for t in gen], "token_logprobs": chosen, "top_logprobs": tops,
                    "text_offset": list(range(len(gen)))}
        return {"choices": [{"index": 0, "text": "", "finish_reason": "length", "logprobs": logprobs}]}

    def chat(self, body):
        user = body["messages"][-1]["content"]
        if body.get("tools"):
            case = self.tool_cases[json.dumps(body["messages"])]
            broken = self.perturb and zlib.crc32(case["id"].encode()) % 4 == 0
            if not case["expect"]:
                message = {"role": "assistant", "content": case["reply"]}
            else:
                calls = []
                for n, e in enumerate(case["expect"]):
                    args = json.dumps(e["arguments"])
                    calls.append({"id": f"call{n}", "type": "function",
                                  "function": {"name": e["name"], "arguments": args[:-3] if broken else args}})
                message = {"role": "assistant", "content": None, "tool_calls": calls}
            return {"choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}]}
        task = self.code_tasks[user.split(coding.INSTRUCTION)[0]]
        code = task["solution"]
        if self.perturb and int(task["id"][1:]) % 4 == 0:
            code = f"def {task['entry']}(*args, **kwargs):\n    raise NotImplementedError\n"
        content = f"Here is the solution.\n\n```python\n{code}```\n"
        return {"choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                             "finish_reason": "stop"}],
                "usage": {"completion_tokens": len(content) // (3 if self.perturb else 4)}}


def serve(perturb: float) -> tuple[http.server.ThreadingHTTPServer, str]:
    handler = type("MockHandler", (Mock,), {"perturb": perturb})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def run(args: list[str], expect: int | None = 0) -> str:
    done = subprocess.run([sys.executable] + args, capture_output=True, text=True, cwd=HERE)
    shown = " ".join(os.path.basename(a) if os.path.exists(a) else a for a in args)
    print(f"\n$ python3 {shown}   -> exit {done.returncode}")
    print(done.stdout.rstrip()[-3000:])
    if done.stderr.strip():
        print("stderr: " + done.stderr.strip()[-1500:])
    if expect is not None and done.returncode != expect:
        raise SystemExit(f"SELFTEST FAILED: expected exit {expect}, got {done.returncode}")
    return done.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keep", help="write outputs here instead of a temporary directory")
    parser.add_argument("--no-coding", action="store_true")
    parser.add_argument("--prompts", type=int, default=60, help="prompts to use (default 60)")
    opts = parser.parse_args()
    work = opts.keep or tempfile.mkdtemp(prefix="gate-selftest-")
    os.makedirs(work, exist_ok=True)
    key_file = os.path.join(work, "key")
    with open(key_file, "w") as handle:
        handle.write(KEY + "\n")

    cases = toolcalls.load_cases(os.path.join(HERE, "toolcases.py"))
    Mock.tool_cases = {json.dumps(c["messages"]): c for c in cases}
    tasks = coding.load_tasks(os.path.join(HERE, "coding_tasks.py"))
    Mock.code_tasks = {t["prompt"]: t for t in tasks}
    _, clean = serve(0.0)
    _, noisy = serve(0.6)
    _, mild = serve(0.04)
    p = lambda name: os.path.join(work, name)  # noqa: E731
    # every k-th prompt, so that every category is covered
    rows = open(os.path.join(HERE, "prompts.jsonl"), encoding="utf-8").read().splitlines()
    step = max(1, len(rows) // opts.prompts)
    with open(p("prompts.jsonl"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(rows[::step]) + "\n")
    common = ["--prompts", p("prompts.jsonl"), "--max-tokens", "48", "--parallel", "4"]

    # perplexity gate
    run(["capture.py", clean, key_file, p("ref.jsonl")] + common + ["--label", "mock reference"])
    run(["capture.py", clean, key_file, p("cand-clean.jsonl"), "--candidate", p("ref.jsonl"), "--parallel", "4",
         "--label", "mock clean"])
    run(["capture.py", noisy, key_file, p("cand-noisy.jsonl"), "--candidate", p("ref.jsonl"), "--parallel", "4",
         "--label", "mock perturbed"])
    run(["capture.py", mild, key_file, p("cand-mild.jsonl"), "--candidate", p("ref.jsonl"), "--parallel", "4",
         "--label", "mock slightly perturbed"])
    # resume: keep the meta line and half the records, run again, expect the same file content
    lines = open(p("cand-clean.jsonl"), encoding="utf-8").read().splitlines()
    half = lines[: 1 + (len(lines) - 1) // 2]
    with open(p("cand-resumed.jsonl"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(half) + "\n" + lines[-1][:40])  # plus a torn line
    out = run(["capture.py", clean, key_file, p("cand-resumed.jsonl"), "--candidate", p("ref.jsonl"),
               "--parallel", "4", "--label", "mock clean"])
    assert f"{len(half) - 1} already done" in out, "resume did not skip finished prompts"
    run(["compare.py", p("ref.jsonl"), p("cand-clean.jsonl")], expect=0)
    run(["compare.py", p("ref.jsonl"), p("cand-resumed.jsonl")], expect=0)
    run(["compare.py", p("ref.jsonl"), p("cand-mild.jsonl")], expect=0)
    out = run(["compare.py", p("ref.jsonl"), p("cand-noisy.jsonl"), "--json", p("noisy.json")], expect=1)
    point = json.load(open(p("noisy.json")))["categories"]["ALL"]["ppl_pct"]
    run(["compare.py", p("ref.jsonl"), p("cand-noisy.jsonl"), "--max-ppl-rise", f"{point:.4f}"], expect=2)

    # decode path: greedy generation with logprobs, nothing teacher-forced
    dec = ["--from", p("ref.jsonl"), "--parallel", "4"]
    run(["decode.py", clean, key_file, p("dec-ref.jsonl")] + dec + ["--label", "mock reference"])
    run(["decode.py", clean, key_file, p("dec-clean.jsonl")] + dec + ["--label", "mock clean"])
    run(["decode.py", mild, key_file, p("dec-mild.jsonl")] + dec + ["--label", "mock slightly perturbed"])
    run(["decode.py", noisy, key_file, p("dec-noisy.jsonl")] + dec + ["--label", "mock perturbed"])
    lines = open(p("dec-clean.jsonl"), encoding="utf-8").read().splitlines()
    half = lines[: 1 + (len(lines) - 1) // 2]
    with open(p("dec-resumed.jsonl"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(half) + "\n" + lines[-1][:40])  # plus a torn line
    out = run(["decode.py", clean, key_file, p("dec-resumed.jsonl")] + dec + ["--label", "mock clean"])
    assert f"{len(half) - 1} already done" in out, "decode resume did not skip finished prompts"
    for cand in ("dec-clean.jsonl", "dec-resumed.jsonl"):
        run(["decode.py", "--compare", p("dec-ref.jsonl"), p(cand), "--json", p("dec-clean.json")], expect=0)
        s = json.load(open(p("dec-clean.json")))["categories"]["ALL"]
        assert s["dnll"] == 0 and s["kl"] == 0 and s["top1_agree_pct"] == 100 and s["identical_pct"] == 100, \
            f"clean decode compare is not exactly 0: {s}"
    run(["decode.py", "--compare", p("dec-ref.jsonl"), p("dec-mild.jsonl")], expect=0)
    run(["decode.py", "--compare", p("dec-ref.jsonl"), p("dec-noisy.jsonl"), "--json", p("dec-noisy.json")], expect=1)
    s = json.load(open(p("dec-noisy.json")))["categories"]["ALL"]
    assert s["identical_pct"] < 100 and s["positions"] < s["prompts"] * 48, "perturbed mock never diverged"
    # a decode file from another prompt set is refused
    lines = open(p("dec-clean.jsonl"), encoding="utf-8").read().splitlines()
    meta = json.loads(lines[0])
    meta["meta"]["source_sha256"] = "0" * 64
    with open(p("dec-other.jsonl"), "w", encoding="utf-8") as handle:
        handle.write("\n".join([json.dumps(meta)] + lines[1:]) + "\n")
    run(["decode.py", "--compare", p("dec-ref.jsonl"), p("dec-other.jsonl"), "--json", p("dec-other.json")], expect=1)
    assert not os.path.exists(p("dec-other.json")), "decode compare accepted a different prompt set"

    # tool calls
    run(["toolcalls.py", clean, key_file, p("tools-ref.jsonl"), "--label", "mock reference"])
    run(["toolcalls.py", clean, key_file, p("tools-clean.jsonl")])
    run(["toolcalls.py", noisy, key_file, p("tools-noisy.jsonl")])
    run(["toolcalls.py", "--compare", p("tools-ref.jsonl"), p("tools-clean.jsonl")], expect=0)
    run(["toolcalls.py", "--compare", p("tools-ref.jsonl"), p("tools-noisy.jsonl")], expect=1)

    # coding
    have_docker = shutil.which("docker") and subprocess.run(
        ["docker", "image", "inspect", "python:3.12-slim"], capture_output=True).returncode == 0
    if opts.no_coding or not have_docker:
        print("\ncoding: skipped (" + ("--no-coding" if opts.no_coding else "docker or python:3.12-slim missing") + ")")
    else:
        lim = ["--limit", "24"]
        run(["coding.py", clean, key_file, p("code-ref.jsonl")] + lim)
        run(["coding.py", noisy, key_file, p("code-noisy.jsonl")] + lim)
        run(["coding.py", "--tokens", p("code-ref.jsonl"), p("code-noisy.jsonl")], expect=0)
        run(["coding.py", "--run", p("code-ref.jsonl"), p("code-ref-res.jsonl")], expect=None)
        assert not os.path.exists(p("code-ref-res.jsonl")), "ran model code without a sandbox"
        run(["coding.py", "--run", p("code-ref.jsonl"), p("code-ref-res.jsonl"), "--sandbox", "docker"])
        run(["coding.py", "--run", p("code-noisy.jsonl"), p("code-noisy-res.jsonl"), "--sandbox", "docker"])
        run(["coding.py", "--compare", p("code-ref-res.jsonl"), p("code-ref-res.jsonl")], expect=0)
        run(["coding.py", "--compare", p("code-ref-res.jsonl"), p("code-noisy-res.jsonl")], expect=1)

    for name in os.listdir(work):
        if name != "key" and KEY in open(os.path.join(work, name), encoding="utf-8", errors="replace").read():
            raise SystemExit(f"SELFTEST FAILED: the API key appears in {name}")
    print(f"\nSELFTEST PASSED (outputs in {work})")
    if not opts.keep:
        shutil.rmtree(work)


if __name__ == "__main__":
    main()
