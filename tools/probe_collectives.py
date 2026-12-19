#!/usr/bin/env python3
"""Weight-free qualification of vLLM's tensor-parallel communicator on a ring.

One process per node, inside the serving image, started at the same time:

    python3 probe_collectives.py --rank R --world-size 4 \
        --master-addr <rank 0 control address> --master-port 29600 [--numerics] [--benchmark]

It builds vLLM's own process groups (torch NCCL group and the PyNCCL
communicator the model uses), then checks all-reduce, all-gather,
reduce-scatter and broadcast from every root:

- eagerly and inside a CUDA graph that is replayed with changed inputs;
- with rank-coded inputs and exact comparison, so a ring that delivers the
  right bytes to the wrong rank, or in the wrong order, fails;
- optionally with cancellation-sensitive inputs (--numerics), reported
  against a rank-order sum, which separates reduction order from corruption.

It loads no model and needs a few hundred MB of GPU memory. Every rank must
print a JSON line with "passed": true and exit 0.

Adapted from scripts/probe_collectives.py in christopherowen/spark-ds41f
(revision 759419e9, Apache-2.0): the one-shot transport branches are removed,
rows use this model's hidden width, and broadcast roots, the loaded NCCL
library and RDMA error counters are added.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
from datetime import timedelta
from pathlib import Path

WIDTH = 5632  # Mistral 5 Flash hidden width
COUNTERS = ("roce_adp_retrans", "packet_seq_err", "out_of_sequence", "np_cnp_sent",
            "rx_read_requests", "rx_write_requests")


def rdma_counters() -> dict:
    out = {}
    for device in sorted(Path("/sys/class/infiniband").iterdir()):
        out[device.name] = {}
        for name in COUNTERS:
            f = device / "ports/1/hw_counters" / name
            if f.exists():
                out[device.name][name] = int(f.read_text())
    return out


def loaded_nccl() -> dict:
    paths = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                    if "libnccl" in line})
    info = {"paths": paths}
    if paths:
        version = ctypes.c_int()
        ctypes.CDLL(paths[0]).ncclGetVersion(ctypes.byref(version))
        info["version_code"] = version.value
        info["sha256"] = hashlib.sha256(Path(paths[0]).read_bytes()).hexdigest()
    return info


def packed_shape(elements: int) -> tuple[int, int]:
    width = WIDTH if elements % WIDTH == 0 else 8
    return elements // width, width


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--master-addr", required=True)
    parser.add_argument("--master-port", type=int, required=True)
    parser.add_argument("--numerics", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--repeat", type=int, default=0,
                        help="all-reduce the same random BF16 input this many times and count "
                             "the distinct results (1 means the sum repeats bit for bit)")
    parser.add_argument("--lengths", type=int, nargs="+",
                        default=[WIDTH, 4 * WIDTH, 16 * WIDTH, 256 * WIDTH, 2048 * WIDTH])
    args = parser.parse_args()
    n, rank = args.world_size, args.rank

    import torch
    import torch.distributed as dist
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        get_tp_group,
        graph_capture,
        init_distributed_environment,
        initialize_model_parallel,
        set_custom_all_reduce,
    )

    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    counters_start = rdma_counters()
    set_custom_all_reduce(False)
    init_distributed_environment(
        world_size=n, rank=rank, local_rank=0,
        distributed_init_method=f"tcp://{args.master_addr}:{args.master_port}",
        timeout=timedelta(seconds=120),
    )
    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(tensor_model_parallel_size=n)
    group = get_tp_group()
    nccl = group.device_communicator.pynccl_comm
    if nccl is None or nccl.disabled:
        raise RuntimeError("PyNCCL communicator is unavailable")

    # The torch NCCL group first: all-reduce, then a broadcast from every root.
    total = n * (n + 1) // 2
    control = torch.tensor([rank + 1], device=device, dtype=torch.float32)
    dist.all_reduce(control)
    assert control.item() == total, control
    for root in range(n):
        value = torch.tensor([100.0 + rank], device=device)
        dist.broadcast(value, src=root)
        assert value.item() == 100.0 + root, (root, value)

    checks = []
    for dtype in (torch.bfloat16, torch.float32):
        for length in sorted({8, 136, 1024, WIDTH, 17 * WIDTH, 205 * WIDTH, 2 * 1024 * 1024}):
            shape = packed_shape(length)
            pattern = (torch.arange(length, device=device) % 7).to(dtype).reshape(shape)
            local = pattern + rank + 1
            scattered = torch.cat([local + 8 * peer for peer in range(n)])

            def collect():
                return (group.all_reduce(local), group.all_gather(local, dim=0),
                        group.reduce_scatter(scattered, dim=0))

            def verify(outputs, step=0):
                ar, ag, rs = outputs
                torch.cuda.synchronize()
                torch.testing.assert_close(ar, pattern * n + total + step * n, rtol=0, atol=0)
                torch.testing.assert_close(
                    ag, torch.cat([pattern + peer + 1 + step for peer in range(n)]), rtol=0, atol=0)
                torch.testing.assert_close(
                    rs, pattern * n + total + (8 * rank + step) * n, rtol=0, atol=0)

            verify(collect())  # also warms connections outside the capture
            graph = torch.cuda.CUDAGraph()
            with graph_capture(device=device) as context:
                with torch.cuda.graph(graph, stream=context.stream):
                    outputs = collect()
            for step in range(1, 5):
                local.add_(1)
                scattered.add_(1)
                graph.replay()
                verify(outputs, step)
            # vLLM's own broadcast path, from every root, with a rank-coded payload.
            for root in range(n):
                payload = torch.full(shape, float(root + 1), device=device, dtype=dtype) \
                    if rank == root else torch.zeros(shape, device=device, dtype=dtype)
                nccl.broadcast(payload, src=root)
                torch.cuda.synchronize()
                assert bool((payload == root + 1).all()), (root, str(dtype), length)
            checks.append({"dtype": str(dtype), "elements_per_rank": length, "graph_replays": 4,
                           "broadcast_roots": n})
            del graph, outputs, local, scattered, pattern

    numerics = []
    if args.numerics:
        base = torch.arange(64, dtype=torch.float32) % 8
        patterns = [(base + 1) * 16777216, (base + 1) / 16, -(base + 1) * 16777216, (base + 1) / 32]
        for dtype in (torch.bfloat16, torch.float32):
            inputs = [v.to(dtype) for v in patterns[:n]]
            exact = sum(v.double() for v in inputs)
            ordered = inputs[0].float()
            for v in inputs[1:]:
                ordered = ordered + v.float()
            ordered = ordered.to(dtype)
            for length in args.lengths:
                local = inputs[rank].to(device).repeat((length + 63) // 64)[:length].contiguous() \
                    .reshape(packed_shape(length))
                observed = group.all_reduce(local).flatten()[:64].cpu()
                numerics.append({
                    "dtype": str(dtype), "elements_per_rank": length,
                    "differs_from_rank_order_sum": int((observed != ordered).sum()),
                    "max_abs_error_vs_float64": float((observed.double() - exact).abs().max()),
                    "prefix_sha256": hashlib.sha256(
                        observed.view(torch.uint8).numpy().tobytes()).hexdigest()})
                del local

    repeats = []
    if args.repeat:
        for tokens in (1, 2, 64, 1024):
            generator = torch.Generator().manual_seed(1000 + rank)
            local = torch.randn(tokens, WIDTH, generator=generator).to(torch.bfloat16).to(device)
            seen = set()
            for _ in range(args.repeat):
                observed = group.all_reduce(local.clone())
                seen.add(hashlib.sha256(observed.cpu().view(torch.uint8).numpy().tobytes()).hexdigest())
            graph = torch.cuda.CUDAGraph()
            with graph_capture(device=device) as context:
                with torch.cuda.graph(graph, stream=context.stream):
                    captured = group.all_reduce(local)
            replayed = set()
            for _ in range(args.repeat):
                graph.replay()
                torch.cuda.synchronize()
                replayed.add(hashlib.sha256(captured.cpu().view(torch.uint8).numpy().tobytes()).hexdigest())
            repeats.append({"tokens": tokens, "distinct_results": len(seen),
                            "distinct_results_in_graph": len(replayed),
                            "graph_matches_eager": replayed <= seen})
            del graph, captured, local

    timings = []
    if args.benchmark:
        for dtype in (torch.bfloat16, torch.float32):
            for length in args.lengths:
                local = torch.full(packed_shape(length), rank + 1, device=device, dtype=dtype)
                scattered = torch.cat([local + 8 * p for p in range(n)])
                operations = {
                    "all_reduce": lambda: group.all_reduce(local),
                    "all_gather": lambda: group.all_gather(local, dim=0),
                    "reduce_scatter": lambda: group.reduce_scatter(scattered, dim=0),
                }
                for name, operation in operations.items():
                    operation()
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with graph_capture(device=device) as context:
                        with torch.cuda.graph(graph, stream=context.stream):
                            outputs = [operation() for _ in range(16)]
                    for _ in range(4):
                        graph.replay()
                    torch.cuda.synchronize()
                    samples = []
                    for _ in range(5):
                        dist.barrier(group=group.cpu_group)
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        for _ in range(16):
                            graph.replay()
                        end.record()
                        end.synchronize()
                        samples.append(round(start.elapsed_time(end) * 1000 / 256, 1))
                    expected = (torch.full_like(local, total) if name == "all_reduce"
                                else torch.cat([torch.full_like(local, p + 1) for p in range(n)])
                                if name == "all_gather"
                                else torch.full_like(local, total + 8 * rank * n))
                    for output in outputs:
                        torch.testing.assert_close(output, expected, rtol=0, atol=0)
                    timings.append({"dtype": str(dtype), "bytes_per_rank": length * dtype.itemsize,
                                    "operation": name, "microseconds_per_call": samples})
                    del graph, outputs
                del local, scattered

    dist.barrier(group=group.cpu_group)
    counters_end = rdma_counters()
    deltas = {dev: {k: v - counters_start[dev][k] for k, v in values.items()}
              for dev, values in counters_end.items()}
    library = loaded_nccl()
    # Which path small all-reduces took: b12x's RDMA all-reduce if this image has it and it is on.
    roce = getattr(group.device_communicator, "roce_ar_comm", None)
    runtime = getattr(roce, "runtime", None)
    roce_path = None if runtime is None else {
        "ring": bool(getattr(runtime, "ring", False)), "rails": int(runtime.rail_count),
        "one_token_bf16": bool(roce.should_use(torch.zeros(1, WIDTH, dtype=torch.bfloat16, device=device)))}
    destroy_distributed_environment()
    print(json.dumps({"rank": rank, "world_size": n, "passed": True, "nccl": library,
                      "roce_all_reduce": roce_path,
                      "checks": len(checks), "numerics": numerics, "repeats": repeats, "timings": timings,
                      "rdma_counter_deltas": deltas}), flush=True)


if __name__ == "__main__":
    main()
