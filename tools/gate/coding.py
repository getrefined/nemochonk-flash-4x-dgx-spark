#!/usr/bin/env python3
"""Small Python programming tasks with hidden tests (tools/gate/coding_tasks.py).

Collect the model's answers (talks to the endpoint, runs nothing):

    python3 coding.py <base url> <api key file> <answers.jsonl> [--parallel 8]

Run the answers' tests in a sandbox (talks to nothing, runs untrusted code):

    python3 coding.py --run <answers.jsonl> <results.jsonl> --sandbox docker

Compare two result files (reference first):

    python3 coding.py --compare <ref-results.jsonl> <cand-results.jsonl> [--max-points-lost 1]

Compare reply lengths of two answer files, reasoning included (an alarm, no verdict):

    python3 coding.py --tokens <ref-answers.jsonl> <cand-answers.jsonl>

Check the task set itself (every reference solution passes, a do-nothing answer fails):

    python3 coding.py --validate --sandbox docker

The model is asked for the function in one ```python block; the last such block of the
reply is extracted (reasoning, which the server returns separately, is ignored). Its tests
are appended and the program runs with no network, no home directory and no writable file
system except a small /tmp, under memory, CPU, process and time limits. A task passes when
the program exits 0.

Model-written code is untrusted. Execution refuses to start without --sandbox:

- docker (preferred): `docker run --rm -i --pull never --network none --read-only
  --tmpfs /tmp --memory 512m --cpus 1 --pids-limit 64 --user 65534:65534 --cap-drop ALL
  --security-opt no-new-privileges <image> python3 -I -`; the program arrives on standard
  input, nothing is mounted;
- bwrap: `bwrap --unshare-all` with read-only /usr, a tmpfs /tmp, no /home and no /etc, and
  address-space, CPU and file-size limits (no process-count limit: prefer docker).
"""
import argparse
import concurrent.futures
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
import uuid

import gatelib

HERE = os.path.dirname(os.path.abspath(__file__))
INSTRUCTION = ("\n\nReply with the complete solution in a single ```python code block. Include any imports "
               "it needs. Do not include tests, example usage or input/output handling.")
FENCE = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)```", re.S | re.I)


def load_tasks(path: str) -> list[dict]:
    import importlib.util
    spec = importlib.util.spec_from_file_location("coding_tasks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TASKS


def extract(content: str) -> str:
    blocks = FENCE.findall(content or "")
    if blocks:
        return blocks[-1]
    return content or ""


# ---- sandboxes ---------------------------------------------------------------------------

def run_docker(program: str, args) -> tuple[int, str]:
    name = f"gate-coding-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    cmd = ["docker", "run", "--rm", "-i", "--pull", "never", "--name", name,
           "--network", "none", "--read-only", "--tmpfs", "/tmp:rw,size=64m,mode=1777",
           "--memory", "512m", "--memory-swap", "512m", "--cpus", "1", "--pids-limit", "64",
           "--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
           "--env", "PYTHONDONTWRITEBYTECODE=1", "--workdir", "/tmp",
           args.image, "python3", "-I", "-"]
    try:
        done = subprocess.run(cmd, input=program.encode(), capture_output=True, timeout=args.timeout)
        return done.returncode, (done.stdout + done.stderr).decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        return 124, f"timed out after {args.timeout} s"


def bwrap_limits() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run_bwrap(program: str, args) -> tuple[int, str]:
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
           "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
           "--symlink", "usr/bin", "/bin", "--proc", "/proc", "--dev", "/dev",
           "--tmpfs", "/tmp", "--chdir", "/tmp", "--clearenv", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
           "/usr/bin/python3", "-I", "-"]
    try:
        done = subprocess.run(cmd, input=program.encode(), capture_output=True, timeout=args.timeout,
                              preexec_fn=bwrap_limits)
        return done.returncode, (done.stdout + done.stderr).decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        return 124, f"timed out after {args.timeout} s"


def sandbox_runner(args):
    if args.sandbox == "docker":
        if not shutil.which("docker"):
            sys.exit("--sandbox docker: docker not found")
        probe = subprocess.run(["docker", "image", "inspect", args.image], capture_output=True)
        if probe.returncode:
            sys.exit(f"--sandbox docker: image {args.image} is not present locally (it is never pulled)")
        return run_docker
    if args.sandbox == "bwrap":
        if not shutil.which("bwrap"):
            sys.exit("--sandbox bwrap: bwrap not found")
        return run_bwrap
    sys.exit("refusing to execute model-written code without --sandbox docker or --sandbox bwrap")


def execute_all(jobs: list[tuple[str, str]], args) -> dict:
    """jobs: (id, program). Returns id -> (exit code, output tail)."""
    runner = sandbox_runner(args)
    out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(runner, program, args): job_id for job_id, program in jobs}
        for future in concurrent.futures.as_completed(futures):
            code, text = future.result()
            out[futures[future]] = (code, text[-2000:])
    return out


# ---- modes -------------------------------------------------------------------------------

def collect(args) -> None:
    url, key_file, out = args.args
    key = gatelib.read_key(key_file)
    extra = json.loads(args.extra)
    tasks = load_tasks(args.tasks)
    if args.limit:
        tasks = tasks[:args.limit]
    meta = {"tool": "gate-coding-answers", "source_sha256": gatelib.file_sha256(args.tasks), "model": args.model,
            "max_tokens": args.max_tokens, "extra": extra, "label": args.label,
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    _, done = gatelib.load_jsonl(out)
    todo = [t for t in tasks if t["id"] not in done]
    print(f"coding: {len(tasks)} tasks, {len(tasks) - len(todo)} already done, {len(todo)} to go", flush=True)
    writer = gatelib.JsonlWriter(out, meta)

    def work(task: dict) -> dict:
        body = {"model": args.model, "messages": [{"role": "user", "content": task["prompt"] + INSTRUCTION}],
                "temperature": 0, "max_tokens": args.max_tokens}
        body.update(extra)
        reply = gatelib.post(url.rstrip("/"), "/v1/chat/completions", body, key)
        choice = reply["choices"][0]
        content = (choice.get("message") or {}).get("content") or ""
        return {"id": task["id"], "finish_reason": choice.get("finish_reason") or "", "content": content,
                "code": extract(content), "tokens": (reply.get("usage") or {}).get("completion_tokens")}

    failed = gatelib.run_parallel(todo, work, writer, args.parallel, "coding")
    writer.close()
    if failed:
        sys.exit(f"{failed} requests failed; run the same command again to retry them")
    print(f"answers in {out}; run them with --run {out} <results.jsonl> --sandbox docker")


def run(args) -> None:
    answers_path, out = args.run
    sandbox_runner(args)  # refuse before reading anything when no sandbox is given
    meta, answers = gatelib.load_jsonl(answers_path)
    tasks = {t["id"]: t for t in load_tasks(args.tasks)}
    if meta.get("source_sha256") != gatelib.file_sha256(args.tasks):
        sys.exit("the answers were collected against a different task file")
    jobs = [(i, a["code"] + "\n\n" + tasks[i]["tests"] + "\n") for i, a in sorted(answers.items())]
    print(f"running {len(jobs)} answers in the {args.sandbox} sandbox, {args.jobs} at a time", flush=True)
    results = execute_all(jobs, args)
    rows = []
    for i in sorted(results):
        code, text = results[i]
        rows.append({"id": i, "passed": code == 0, "exit": code, "output": "" if code == 0 else text,
                     "finish_reason": answers[i]["finish_reason"]})
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"meta": {**meta, "tool": "gate-coding-results", "sandbox": args.sandbox}}) + "\n")
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    passed = sum(r["passed"] for r in rows)
    truncated = sum(r["finish_reason"] == "length" for r in rows)
    print(f"passed {passed}/{len(rows)} ({100 * passed / max(len(rows), 1):.1f}%), "
          f"{truncated} replies hit the token limit")
    for r in rows:
        if not r["passed"]:
            last = r["output"].strip().splitlines()[-1:] or [""]
            print(f"  {r['id']} fail (exit {r['exit']}): {last[0][:160]}")


def validate(args) -> None:
    tasks = load_tasks(args.tasks)
    good = [(t["id"], t["solution"] + "\n\n" + t["tests"] + "\n") for t in tasks]
    dummy = [(t["id"], f"def {t['entry']}(*args, **kwargs):\n    return None\n\n\n{t['tests']}\n") for t in tasks]
    ok = execute_all(good, args)
    bad = execute_all(dummy, args)
    passed = [i for i, (c, _) in ok.items() if c == 0]
    vacuous = [i for i, (c, _) in bad.items() if c == 0]
    print(f"{len(tasks)} tasks; reference solution passes {len(passed)}; do-nothing answer passes {len(vacuous)}")
    for i in sorted(set(ok) - set(passed)):
        print(f"  reference FAILS {i}: {ok[i][1].strip().splitlines()[-1:]}")
    for i in sorted(vacuous):
        print(f"  tests do not reject a do-nothing answer: {i}")
    ids = [t["id"] for t in tasks]
    if len(set(ids)) != len(ids):
        print("  duplicate task ids")
    sys.exit(0 if len(passed) == len(tasks) and not vacuous and len(set(ids)) == len(ids) else 1)


def compare(args) -> int:
    ref_meta, refs = gatelib.load_jsonl(args.compare[0])
    cand_meta, cands = gatelib.load_jsonl(args.compare[1])
    if ref_meta.get("source_sha256") != cand_meta.get("source_sha256"):
        print("warning: the two runs used different task files", file=sys.stderr)
    shared = sorted(set(refs) & set(cands))
    missing = sorted(set(refs) ^ set(cands))
    lost = [i for i in shared if refs[i]["passed"] and not cands[i]["passed"]]
    gained = [i for i in shared if not refs[i]["passed"] and cands[i]["passed"]]
    rp = sum(refs[i]["passed"] for i in shared)
    cp = sum(cands[i]["passed"] for i in shared)
    n = len(shared)
    net_pts = 100 * (cp - rp) / max(n, 1)
    print(f"tasks compared {n}" + (f"  (not in both files: {len(missing)})" if missing else ""))
    print(f"reference {rp}/{n} ({100 * rp / max(n, 1):.1f}%)  candidate {cp}/{n} ({100 * cp / max(n, 1):.1f}%)")
    print(f"pass -> fail {len(lost)}: {' '.join(lost) or '-'}")
    print(f"fail -> pass {len(gained)}: {' '.join(gained) or '-'}")
    print(f"net change {cp - rp:+d} tasks = {net_pts:+.2f} points; "
          f"exact McNemar p = {gatelib.mcnemar_exact(len(lost), len(gained)):.3f}")
    if missing:
        print("VERDICT INCONCLUSIVE: the files do not cover the same tasks")
        return 2
    if -net_pts <= args.max_points_lost + 1e-9:
        print(f"VERDICT PASS: {max(0.0, -net_pts):.2f} points lost, limit {args.max_points_lost}")
        return 0
    print(f"VERDICT FAIL: {-net_pts:.2f} points lost, limit {args.max_points_lost}")
    return 1


def tokens(args) -> None:
    """Reply length (reasoning included) per task, candidate against reference. No verdict: a model
    that reasons for longer is slower to an answer at the same tokens a second, and perplexity
    does not show it."""
    ref_meta, refs = gatelib.load_jsonl(args.tokens[0])
    cand_meta, cands = gatelib.load_jsonl(args.tokens[1])
    shared = [i for i in sorted(set(refs) & set(cands))
              if refs[i].get("tokens") is not None and cands[i].get("tokens") is not None]
    if not shared:
        sys.exit("no task has a token count in both files (collected before counts were recorded?)")
    pairs = [(refs[i]["tokens"], cands[i]["tokens"]) for i in shared]

    def change(sample: list) -> float:
        return 100 * (sum(c for _, c in sample) / max(sum(r for r, _ in sample), 1) - 1)

    lo, hi = gatelib.bootstrap_ci({"all": pairs}, change)
    limit_r, limit_c = ref_meta.get("max_tokens"), cand_meta.get("max_tokens")
    print(f"tasks with token counts in both files {len(shared)}")
    for name, k, runs, limit in (("reference", 0, refs, limit_r), ("candidate", 1, cands, limit_c)):
        counts = sorted(p[k] for p in pairs)
        cut = sum(runs[i]["finish_reason"] == "length" for i in shared)
        print(f"{name:9}  total {sum(counts):7d}  median {counts[len(counts) // 2]:5d}  "
              f"largest {counts[-1]:5d}  cut off at the limit ({limit}): {cut}")
    print(f"total reply tokens {change(pairs):+.1f}% (95% CI {lo:+.1f}% to {hi:+.1f}%)")
    longest = sorted(shared, key=lambda i: -max(refs[i]["tokens"], cands[i]["tokens"]))[:5]
    print("longest: " + "  ".join(f"{i} {refs[i]['tokens']}->{cands[i]['tokens']}" for i in longest))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("args", nargs="*", help="<base url> <api key file> <answers.jsonl> (collect mode)")
    parser.add_argument("--run", nargs=2, metavar=("ANSWERS", "RESULTS"))
    parser.add_argument("--compare", nargs=2, metavar=("REF", "CAND"))
    parser.add_argument("--tokens", nargs=2, metavar=("REF_ANSWERS", "CAND_ANSWERS"),
                        help="compare reply lengths of two answer files (no verdict)")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--sandbox", choices=["docker", "bwrap"])
    parser.add_argument("--image", default="python:3.12-slim", help="docker image, must exist locally")
    parser.add_argument("--jobs", type=int, default=4, help="sandboxes at a time (default 4)")
    parser.add_argument("--timeout", type=float, default=20, help="seconds per program (default 20)")
    parser.add_argument("--tasks", default=os.path.join(HERE, "coding_tasks.py"))
    parser.add_argument("--model", default=gatelib.DEFAULT_MODEL)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=8192,
                        help="reply budget including reasoning (default 8192)")
    parser.add_argument("--extra", default="{}", help="JSON object merged into every request body")
    parser.add_argument("--max-points-lost", type=float, default=1.0)
    parser.add_argument("--label", default="")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.compare:
        sys.exit(compare(args))
    if args.tokens:
        tokens(args)
        return
    if args.validate:
        validate(args)
    elif args.run:
        run(args)
    elif len(args.args) == 3:
        collect(args)
    else:
        parser.error("need <base url> <api key file> <answers.jsonl>, --run, --compare or --validate")


if __name__ == "__main__":
    main()
