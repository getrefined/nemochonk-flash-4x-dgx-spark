"""Shared helpers for the accuracy gate tools (standard library only).

Conventions follow tools/needle.py: the base URL and the API key file are command-line
arguments, the key is read at run time and never printed or written anywhere.
"""
import concurrent.futures
import hashlib
import json
import math
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request

DEFAULT_MODEL = "mistral-5-flash"


def read_key(path: str) -> str:
    # Same rule as the other tools: a bare key or a KEY=value line.
    with open(path) as handle:
        return handle.read().strip().split("=", 1)[-1]


def post(base_url: str, path: str, body: dict, key: str, timeout: float = 1800, retries: int = 3) -> dict:
    """POST JSON and return the decoded reply. Retries connection errors and 5xx replies."""
    data = json.dumps(body).encode()
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    for attempt in range(retries + 1):
        request = urllib.request.Request(base_url.rstrip("/") + path, data, headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read()[:500].decode("utf-8", "replace")
            if error.code < 500 or attempt == retries:
                raise RuntimeError(f"HTTP {error.code} from {path}: {detail}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt == retries:
                raise RuntimeError(f"request to {path} failed: {error}") from None
        time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def file_sha256(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def ids_sha(ids: list) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16]


def load_jsonl(path: str) -> tuple[dict, dict]:
    """Return (meta, records by id). A torn last line from an interrupted run is ignored."""
    meta, records = {}, {}
    if not os.path.exists(path):
        return meta, records
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "meta" in row:
                meta = row["meta"]
            else:
                records[row["id"]] = row
    return meta, records


class JsonlWriter:
    """Append-only, thread-safe JSONL output. Writes the meta line when the file is new."""

    def __init__(self, path: str, meta: dict):
        old_meta, _ = load_jsonl(path)
        if os.path.exists(path):
            # drop a torn last line left by an interrupted run, so new records start on a fresh line
            with open(path, "rb+") as handle:
                data = handle.read()
                if data and not data.endswith(b"\n"):
                    handle.truncate(data.rfind(b"\n") + 1)
        if old_meta:
            for field in ("tool", "mode", "source_sha256"):
                if field in meta and old_meta.get(field) != meta.get(field):
                    sys.exit(f"{path} was started with a different {field} "
                             f"({old_meta.get(field)!r} vs {meta.get(field)!r}); use a new output file")
        self.handle = open(path, "a", encoding="utf-8")
        self.lock = threading.Lock()
        if not old_meta:
            self.write({"meta": meta})

    def write(self, row: dict) -> None:
        line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        with self.lock:
            self.handle.write(line + "\n")
            self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def run_parallel(items: list, work, writer: JsonlWriter, parallel: int, label: str) -> int:
    """Run work(item) -> record for every item, writing each record as it completes.

    Returns the number of items that failed (they are not written, so a re-run retries them).
    """
    failed = 0
    done = 0
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        futures = {pool.submit(work, item): item for item in items}
        for future in concurrent.futures.as_completed(futures):
            item = futures[future]
            try:
                writer.write(future.result())
                done += 1
            except Exception as error:  # report and carry on; the re-run picks it up
                failed += 1
                print(f"{label} {item['id']}: FAILED {error}", file=sys.stderr, flush=True)
            if (done + failed) % 10 == 0 or done + failed == len(items):
                rate = done / max(time.time() - start, 1e-9)
                print(f"{label}: {done + failed}/{len(items)} ({failed} failed, {rate:.2f}/s)", flush=True)
    return failed


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for b and c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bootstrap_ci(groups: dict, stat, reps: int = 2000, seed: int = 20261219,
                 level: float = 0.95) -> tuple[float, float]:
    """Stratified percentile bootstrap. groups maps stratum -> list of units; stat(units) -> float.

    Units are resampled with replacement within each stratum, so the category mix of the
    prompt set stays fixed, as it is by design.
    """
    rng = random.Random(seed)
    values = []
    strata = [units for units in groups.values() if units]
    for _ in range(reps):
        sample = []
        for units in strata:
            sample.extend(units[rng.randrange(len(units))] for _ in range(len(units)))
        values.append(stat(sample))
    values.sort()
    lo = values[int((1 - level) / 2 * reps)]
    hi = values[min(reps - 1, int((1 + level) / 2 * reps))]
    return lo, hi
