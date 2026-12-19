#!/usr/bin/env python3
"""Tool-call validity check over the cases in tools/gate/toolcases.py.

Run against an endpoint:

    python3 toolcalls.py <base url> <api key file> <out.jsonl> [--parallel 8]

Compare two runs (reference first):

    python3 toolcalls.py --compare <ref.jsonl> <cand.jsonl>

Each case goes to /v1/chat/completions with its `tools` (temperature 0, tool_choice auto),
so it exercises the server's own template and tool-call parser. Every reply is put in one
of four classes:

- malformed: a tool call that does not parse (arguments not a JSON object), names a function
  that was not offered, or breaks the function's schema (a required argument missing, a
  wrong type, a value outside an enum, an argument the schema forbids); or tool-call markup
  left unparsed in the text (`[TOOL_CALLS]`, or a bare {"name": ..., "arguments": ...});
- fail: well formed but wrong: the wrong function, the wrong number of calls, a checked
  argument with the wrong value, a call where none was needed, no call where one was, or an
  empty or truncated reply;
- pass: everything right;
- error: the request itself failed (not written to the file, so a re-run retries it).

The run prints the pass rate per kind and every malformed reply verbatim.
Compare mode prints newly failing and newly passing cases, the net change, an exact McNemar
p-value, and every case that is malformed in the candidate but not in the reference.
Exit code: 0 when no new malformed reply appeared, 1 otherwise (compare mode); the run
itself exits 0 unless requests failed.
"""
import argparse
import json
import math
import os
import re
import sys
import time

import gatelib

HERE = os.path.dirname(os.path.abspath(__file__))
TYPES = {"string": (str,), "boolean": (bool,), "object": (dict,), "array": (list,), "null": (type(None),)}


def type_ok(value, name: str) -> bool:
    if name == "integer":
        return (isinstance(value, int) and not isinstance(value, bool)) or \
               (isinstance(value, float) and value.is_integer())
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, TYPES.get(name, (object,)))


def validate(value, schema: dict, path: str = "arguments") -> list[str]:
    """Errors of value against a JSON Schema subset (type, enum, properties, required, items,
    additionalProperties)."""
    errors = []
    types = schema.get("type")
    if types is not None:
        names = types if isinstance(types, list) else [types]
        if not any(type_ok(value, t) for t in names):
            return [f"{path}: expected {'/'.join(names)}, got {type(value).__name__} {json.dumps(value)[:80]}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {json.dumps(value)[:80]} is not one of {schema['enum']}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"{path}: required argument '{name}' missing")
        for name, item in value.items():
            if name in props:
                errors.extend(validate(item, props[name], f"{path}.{name}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: argument '{name}' is not in the schema")
            elif isinstance(schema.get("additionalProperties"), dict):
                errors.extend(validate(item, schema["additionalProperties"], f"{path}.{name}"))
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, item in enumerate(value):
            errors.extend(validate(item, schema["items"], f"{path}[{i}]"))
    return errors


def norm(value):
    if isinstance(value, str):
        return " ".join(value.casefold().split())
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return value


def same(expected, actual) -> bool:
    """Value match: strings casefolded and whitespace-normalised, numbers numerically, lists
    order-insensitively, dicts on the reference's keys."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(k in actual and same(v, actual[k]) for k, v in expected.items())
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        left = list(actual)
        for item in expected:
            match = next((i for i, a in enumerate(left) if same(item, a)), None)
            if match is None:
                return False
            left.pop(match)
        return True
    if isinstance(expected, bool) or isinstance(actual, bool):
        return expected is actual
    return norm(expected) == norm(actual)


LEAKED = re.compile(r"\[TOOL_CALLS\]|\[ARGS\]|^\s*\[?\s*\{\s*\"name\"\s*:\s*\"[^\"]+\"\s*,\s*\"arguments\"", re.S)


def check(case: dict, message: dict, finish: str) -> tuple[str, list[str]]:
    """Classify one reply: ('pass' | 'fail' | 'malformed', reasons)."""
    tools = {t["function"]["name"]: t["function"] for t in case["tools"]}
    calls = message.get("tool_calls") or []
    content = message.get("content") or ""
    malformed, parsed = [], []
    for i, call in enumerate(calls):
        function = call.get("function") or {}
        name = function.get("name")
        if name not in tools:
            malformed.append(f"call {i}: function {name!r} was not offered")
            continue
        raw = function.get("arguments")
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
        except (json.JSONDecodeError, TypeError):
            malformed.append(f"call {i}: arguments do not parse as JSON: {str(raw)[:200]!r}")
            continue
        if not isinstance(args, dict):
            malformed.append(f"call {i}: arguments are not a JSON object")
            continue
        errors = validate(args, tools[name].get("parameters", {"type": "object"}))
        if errors:
            malformed.extend(f"call {i} ({name}): {e}" for e in errors)
            continue
        parsed.append((name, args))
    if LEAKED.search(content):
        malformed.append("tool-call markup left unparsed in the text")
    if malformed:
        return "malformed", malformed

    expect = case["expect"]
    if not expect:
        if parsed:
            return "fail", [f"called {', '.join(n for n, _ in parsed)} where no tool was needed"]
        if not content.strip():
            return "fail", ["empty reply" + (" (truncated)" if finish == "length" else "")]
        return "pass", []
    if not parsed:
        return "fail", ["no tool call" + (" (truncated)" if finish == "length" else "")]
    reasons = []
    want = sorted(e["name"] for e in expect)
    got = sorted(n for n, _ in parsed)
    if want != got:
        reasons.append(f"expected calls {want}, got {got}")
    left = list(parsed)
    for e in expect:
        checked = {k: e["arguments"][k] for k in e.get("check", [])}
        match = next((i for i, (n, a) in enumerate(left) if n == e["name"] and same(checked, a)), None)
        if match is None:
            candidates = [a for n, a in left if n == e["name"]]
            if candidates and want == got:
                reasons.append(f"{e['name']}: expected {json.dumps(checked)}, got "
                               f"{json.dumps({k: candidates[0].get(k) for k in checked})}")
        else:
            left.pop(match)
    return ("fail", reasons) if reasons else ("pass", [])


def load_cases(path: str) -> list[dict]:
    import importlib.util
    spec = importlib.util.spec_from_file_location("toolcases", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CASES


def report(records: dict) -> None:
    kinds = {}
    for r in records.values():
        kinds.setdefault(r["kind"], []).append(r["status"])
    for kind in sorted(kinds):
        s = kinds[kind]
        print(f"{kind:10s} {s.count('pass'):3d}/{len(s):3d} pass  {s.count('fail'):3d} fail  "
              f"{s.count('malformed'):3d} malformed")
    allst = [r["status"] for r in records.values()]
    print(f"{'ALL':10s} {allst.count('pass'):3d}/{len(allst):3d} pass ({100 * allst.count('pass') / max(len(allst), 1):.1f}%)  "
          f"{allst.count('fail'):3d} fail  {allst.count('malformed'):3d} malformed")
    for r in sorted(records.values(), key=lambda r: r["id"]):
        if r["status"] == "malformed":
            print(f"\nMALFORMED {r['id']} ({r['kind']}): {'; '.join(r['reasons'])}")
            print("reply: " + json.dumps(r["reply"], ensure_ascii=False))
    fails = [r for r in records.values() if r["status"] == "fail"]
    if fails:
        print("\nfailures:")
        for r in sorted(fails, key=lambda r: r["id"]):
            print(f"  {r['id']} ({r['kind']}): {'; '.join(r['reasons'])}")


def compare(ref_path: str, cand_path: str) -> int:
    ref_meta, refs = gatelib.load_jsonl(ref_path)
    cand_meta, cands = gatelib.load_jsonl(cand_path)
    if ref_meta.get("source_sha256") != cand_meta.get("source_sha256"):
        print("warning: the two runs used different case files", file=sys.stderr)
    shared = sorted(set(refs) & set(cands))
    missing = sorted(set(refs) ^ set(cands))
    newly_failing = [i for i in shared if refs[i]["status"] == "pass" and cands[i]["status"] != "pass"]
    newly_passing = [i for i in shared if refs[i]["status"] != "pass" and cands[i]["status"] == "pass"]
    new_malformed = [i for i in shared if cands[i]["status"] == "malformed" and refs[i]["status"] != "malformed"]
    rp = sum(refs[i]["status"] == "pass" for i in shared)
    cp = sum(cands[i]["status"] == "pass" for i in shared)
    print(f"cases compared {len(shared)}" + (f"  (not in both files: {len(missing)})" if missing else ""))
    print(f"reference pass {rp}  candidate pass {cp}  net {cp - rp:+d}")
    print(f"newly failing {len(newly_failing)}: {' '.join(newly_failing) or '-'}")
    print(f"newly passing {len(newly_passing)}: {' '.join(newly_passing) or '-'}")
    print(f"exact McNemar p = {gatelib.mcnemar_exact(len(newly_failing), len(newly_passing)):.3f}")
    print(f"malformed: reference {sum(refs[i]['status'] == 'malformed' for i in shared)}, "
          f"candidate {sum(cands[i]['status'] == 'malformed' for i in shared)}, new {len(new_malformed)}")
    for i in new_malformed:
        print(f"\nNEW MALFORMED {i} ({cands[i]['kind']}): {'; '.join(cands[i]['reasons'])}")
        print("reply: " + json.dumps(cands[i]["reply"], ensure_ascii=False))
    if missing:
        print("VERDICT INCONCLUSIVE: the files do not cover the same cases")
        return 2
    print("VERDICT " + ("PASS: no new malformed tool call" if not new_malformed
                        else f"FAIL: {len(new_malformed)} new malformed tool calls"))
    return 0 if not new_malformed else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("args", nargs="*", help="<base url> <api key file> <out.jsonl>")
    parser.add_argument("--compare", nargs=2, metavar=("REF", "CAND"))
    parser.add_argument("--report", metavar="RUN.jsonl", help="print the summary of an existing run")
    parser.add_argument("--cases", default=os.path.join(HERE, "toolcases.py"))
    parser.add_argument("--model", default=gatelib.DEFAULT_MODEL)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=4096,
                        help="reply budget; the model always reasons first (default 4096)")
    parser.add_argument("--extra", default="{}", help="JSON object merged into every request body")
    parser.add_argument("--label", default="")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.compare:
        sys.exit(compare(*args.compare))
    if args.report:
        report(gatelib.load_jsonl(args.report)[1])
        return
    if len(args.args) != 3:
        parser.error("need <base url> <api key file> <out.jsonl>, or --compare REF CAND")
    url, key_file, out = args.args
    key = gatelib.read_key(key_file)
    extra = json.loads(args.extra)
    cases = load_cases(args.cases)
    if args.limit:
        cases = cases[:args.limit]
    meta = {"tool": "gate-toolcalls", "source_sha256": gatelib.file_sha256(args.cases), "model": args.model,
            "max_tokens": args.max_tokens, "extra": extra, "label": args.label,
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    _, done = gatelib.load_jsonl(out)
    todo = [c for c in cases if c["id"] not in done]
    print(f"toolcalls: {len(cases)} cases, {len(cases) - len(todo)} already done, {len(todo)} to go", flush=True)
    writer = gatelib.JsonlWriter(out, meta)

    def work(case: dict) -> dict:
        body = {"model": args.model, "messages": case["messages"], "tools": case["tools"],
                "tool_choice": "auto", "temperature": 0, "max_tokens": args.max_tokens}
        body.update(extra)
        choice = gatelib.post(url.rstrip("/"), "/v1/chat/completions", body, key)["choices"][0]
        message = choice.get("message") or {}
        finish = choice.get("finish_reason") or ""
        status, reasons = check(case, message, finish)
        reply = {k: message.get(k) for k in ("content", "tool_calls") if message.get(k) is not None}
        return {"id": case["id"], "kind": case["kind"], "status": status, "reasons": reasons,
                "finish_reason": finish, "reply": reply}

    failed = gatelib.run_parallel(todo, work, writer, args.parallel, "toolcalls")
    writer.close()
    report(gatelib.load_jsonl(out)[1])
    if failed:
        sys.exit(f"{failed} requests failed; run the same command again to retry them")


if __name__ == "__main__":
    main()
