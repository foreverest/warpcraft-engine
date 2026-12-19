#!/usr/bin/env python3
"""Compare stock Warp CPU and prototype Metal rendering on Apple silicon."""
from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numpy as np
import torch
import warp as wp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.benchmark_random_pose_render import assign_random_room_poses, authored_room_cells
from benchmarks.benchmark_utils import benchmark_git_metadata
from benchmarks.metal.renderer import MetalRenderer, compile_renderer
from benchmarks.metal.report import write_report
from benchmarks.metal.validation import (
    check, check_gameplay, check_goldens, save_comparison, save_overview, snapshot, start_walk, walk_actions,
)
from warpcraft.env.escape_room import create_escape_room


CASES = [(1, 32), (1, 64), (1, 256), (1, 512), (16, 64), (64, 64), (256, 64), (256, 32)]


def startup() -> dict:
    """First use in this process. Leave the machine's compiler caches intact."""
    start = perf_counter_ns()
    with closing(create_escape_room(num_worlds=1, exec_mode=0, render_width=64, render_height=64)) as env:
        created = perf_counter_ns()
        env.render(force=True)
        cpu = perf_counter_ns()
        compile_renderer()
        compiled = perf_counter_ns()
        metal = MetalRenderer(env)
        torch.mps.synchronize()
        ready = perf_counter_ns()
        metal.render()
        done = perf_counter_ns()
    return {
        "create_cpu_env_ms": (created - start) / 1e6, "cpu_first_render_ms": (cpu - created) / 1e6,
        "compile_shader_ms": (compiled - cpu) / 1e6, "metal_setup_ms": (ready - compiled) / 1e6,
        "metal_first_render_ms": (done - ready) / 1e6,
    }


def measure(operation, warmup, steps) -> list[int]:
    for i in range(warmup):
        operation(i)
    samples = []
    for i in range(warmup, warmup + steps):
        t = perf_counter_ns()
        operation(i)
        samples.append(perf_counter_ns() - t)
    return samples


def summarize(samples, worlds) -> dict:
    times = np.asarray(samples) / 1e6
    return {
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "batches_per_second": float(1000 / times.mean()),
        "worlds_per_second": float(1000 * worlds / times.mean()),
    }


def run_case(env, args) -> dict:
    n, size = env.num_worlds, env.render_width
    metal = MetalRenderer(env)
    cells = authored_room_cells(world_shape=env.window_shape, wall_thickness=1, separator_thickness=None)
    samples = {key: [] for key in ("cpu_render", "metal_render", "cpu_step", "cpu_total", "metal_total",
                                   "metal_dispatch", "metal_full_upload")}
    checks = {}
    for trial in range(args.trials):
        seed = args.seed + trial
        actions = walk_actions(args.warmup + args.steps, n, seed).unbind()
        env.reset()
        assign_random_room_poses(env, cells, "random", seed)
        metal.render()  # Refresh the static volume after the previous trajectory.

        def step(i):
            env.episode.action.copy_(actions[i])
            env.step()

        def cpu_total(i):
            step(i)
            env.render(force=True)

        def metal_total(i):
            step(i)
            metal.render()

        def dispatch(i):
            metal.dispatch_resident()
            torch.mps.synchronize()

        def record(name, operation):
            samples[name].append(measure(operation, args.warmup, args.steps))

        # Keep the same pose for a whole trial and alternate backend order.
        # All Metal calls complete before the timer stops, including CPU readback
        # of RGBA, depth and block hits except in the dispatch-only diagnostic.
        order = ["cpu", "metal"] if trial % 2 == 0 else ["metal", "cpu"]
        frames = {}
        for backend in order:
            if backend == "cpu":
                record("cpu_render", lambda i: env.render(force=True))
            else:
                record("metal_render", lambda i: metal.render(static_voxels=True))
            frames[backend] = snapshot(env)
        checks[f"pose_{trial}"] = check(frames["cpu"], frames["metal"], "random pose")
        if trial == 0 and n == 1 and size >= 256:
            save_comparison(args.output / f"pose_{size}.png", frames["cpu"], frames["metal"])
        record("metal_dispatch", dispatch)
        record("metal_full_upload", lambda i: metal.render())

        start_walk(env)
        record("cpu_step", step)
        for backend in order:
            start_walk(env)
            record(backend + "_total", cpu_total if backend == "cpu" else metal_total)
            frames[backend] = snapshot(env)
        checks[f"walk_{trial}"] = check(frames["cpu"], frames["metal"], "final gameplay frame")

    stats = {name: summarize(times, n) for name, times in samples.items()}
    return {
        "worlds": n, "size": size, "stats": stats, "checks": checks, "samples_ns": samples,
        "render_speedup": stats["cpu_render"]["median_ms"] / stats["metal_render"]["median_ms"],
        "total_speedup": stats["cpu_total"]["median_ms"] / stats["metal_total"]["median_ms"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "logdir" / "metal-benchmark")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--case", choices=[f"{n}x{size}" for n, size in CASES], action="append",
                        help="Limit to WORLDSxSIZE, e.g. 1x512. Repeat to select more cases.")
    args = parser.parse_args()
    if min(args.steps, args.trials) <= 0 or args.warmup < 0:
        parser.error("steps and trials must be positive and warmup must be nonnegative")
    if not torch.backends.mps.is_available():
        parser.error("Metal requires an MPS-enabled Mac with GPU access")
    args.output.mkdir(parents=True, exist_ok=True)
    print("warpcraft_metal_render_benchmark")
    metadata = {
        **benchmark_git_metadata(),
        "utc": datetime.now(timezone.utc).isoformat(), "macos": platform.mac_ver()[0],
        "gpu": torch.backends.mps.get_name(), "gpu_cores": torch.backends.mps.get_core_count(),
        "python": platform.python_version(), "torch": str(torch.__version__), "warp": wp.__version__,
        "seed": args.seed, "trials": args.trials, "steps": args.steps, "warmup": args.warmup,
    }
    for key, value in metadata.items():
        print(f"{key}={value}")
    data = {"metadata": metadata, "startup": startup(), "goldens": check_goldens(),
            "gameplay": check_gameplay(walk_actions(40, 2, args.seed), args.output), "cases": []}
    print("CPU and Metal matched the golden poses, gameplay, edit, reset and sky checks.", flush=True)
    for n, size in CASES:
        if args.case and f"{n}x{size}" not in args.case:
            continue
        with closing(create_escape_room(num_worlds=n, exec_mode=0, auto_reset=True, rand_seed=args.seed,
                                       render_width=size, render_height=size)) as env:
            result = run_case(env, args)
        data["cases"].append(result)
        (args.output / "results.json").write_text(json.dumps(data, indent=2) + "\n")
        print(f"worlds={n} size={size} render_speedup={result['render_speedup']:.2f} "
              f"total_speedup={result['total_speedup']:.2f}", flush=True)
    save_overview(args.output)
    write_report(data, args.output)
    print(f"results={args.output / 'results.json'}")
    print(f"report={args.output / 'report.md'}")


if __name__ == "__main__":
    main()
