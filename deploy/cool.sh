#!/bin/bash
# Run once after each start, UNDER LOAD: moves the engine's busy-waiting helper threads to the
# GB10's efficient cores (CPUs 0-4 and 10-14) on every node; the worker's main thread stays on
# the fast cores. A restart undoes it. From cool.sh in
# willyb23/NemoChonk-Flash-422B-four-DGX-Spark-vLLM (Apache-2.0), which reports 90 C on the
# chip without it.   deploy/cool.sh [--dry-run]
set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/lib.sh"
for ((r = 0; r < N; r++)); do
  ssh -o BatchMode=yes "${NODE_SSH[$r]}" "docker exec -i m5f python3 -I - ${1:-}" <<'R'
import glob, os, socket, sys, time
EFF = {0, 1, 2, 3, 4, 10, 11, 12, 13, 14}; me = socket.gethostname()
pids = [int(x) for x in os.listdir("/proc") if x.isdigit() and int(x) != os.getpid()]
def ticks():
    r = {}
    for p in pids:
        for t in glob.glob(f"/proc/{p}/task/*"):
            try:
                s = open(t + "/stat").read(); c = s[s.index("(") + 1:s.rindex(")")]; f = s[s.rindex(")") + 2:].split()
                r[(p, int(t.rsplit("/", 1)[1]))] = (int(f[11]) + int(f[12]), c)
            except OSError: pass
    return r
a = ticks(); time.sleep(2); b = ticks(); hz = os.sysconf("SC_CLK_TCK"); out = []
for k, (v, c) in b.items():
    load = (v - a.get(k, (v, ""))[0]) / hz / 2
    if load < .5: continue
    p, t = k; main_worker = p == t and c.startswith("VLLM::W")
    state = "stays (main worker)" if main_worker else "already there" if os.sched_getaffinity(t) <= EFF else "moved"
    if state == "moved" and "--dry-run" not in sys.argv:
        try: os.sched_setaffinity(t, EFF)
        except OSError as e: state = f"NOT moved ({e.strerror})"
    out.append(f"{c} {100 * load:.0f}% {state}")
chip = max(int(open(z).read()) for z in glob.glob("/sys/class/thermal/thermal_zone*/temp")) // 1000
print(f"{me}: chip {chip}C; " + ("; ".join(out) or "no busy threads (run it under load)"))
R
done
