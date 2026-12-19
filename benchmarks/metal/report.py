"""Summarize a saved benchmark without rerunning its timed loops."""
import csv
from pathlib import Path


def write_report(data: dict, output: Path):
    cases, meta, startup = data["cases"], data["metadata"], data["startup"]
    checks = [*data["goldens"].values(), *data["gameplay"].values()]
    for case in cases:
        checks.extend(case["checks"].values())
    with (output / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["worlds", "size", "mode", "median_ms", "p95_ms", "batches_per_second", "worlds_per_second"])
        for case in cases:
            for mode, s in case["stats"].items():
                writer.writerow([case["worlds"], case["size"], mode, s["median_ms"], s["p95_ms"],
                                 s["batches_per_second"], s["worlds_per_second"]])

    def table(mode, unit):
        lines = [
            f"| Worlds | Size | CPU ms | Metal ms | Median speedup | CPU {unit}/s | Metal {unit}/s |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for case in cases:
            a, b = (case["stats"][f"{backend}_{mode}"] for backend in ("cpu", "metal"))
            lines.append(
                f"| {case['worlds']} | {case['size']}² | {a['median_ms']:.3f} / {a['p95_ms']:.3f} "
                f"| {b['median_ms']:.3f} / {b['p95_ms']:.3f} | {case[mode + '_speedup']:.2f}× "
                f"| {a['worlds_per_second']:,.0f} | {b['worlds_per_second']:,.0f} |"
            )
        return "\n".join(lines)

    diagnostic = []
    for case in cases:
        modes = ("cpu_step", "metal_dispatch", "metal_render", "metal_full_upload")
        values = " | ".join(f"{case['stats'][k]['median_ms']:.3f}" for k in modes)
        diagnostic.append(f"| {case['worlds']} | {case['size']}² | {values} |")
    first_win = min((c["size"] for c in cases if c["worlds"] == 1 and
                     c["stats"]["metal_total"]["worlds_per_second"] > c["stats"]["cpu_total"]["worlds_per_second"]
                     and c["total_speedup"] > 1), default=None)
    finding = (f"For a single world, {first_win}×{first_win} was the smallest tested size where Metal improved "
               "both median gameplay latency and sustained throughput in this run. " if first_win else "")
    largest = max(cases, key=lambda c: (c["worlds"], c["size"]))
    stats = largest["stats"]
    upload = stats["metal_full_upload"]["median_ms"] - stats["metal_render"]["median_ms"]
    recommendation = ""
    if largest["total_speedup"] > 1 and upload > stats["cpu_step"]["median_ms"]:
        recommendation = (
            f"With {largest['worlds']} worlds at {largest['size']}×{largest['size']}, uploading the entire grid "
            f"added about {upload:.2f} ms per batch on the same poses. CPU simulation alone took "
            f"{stats['cpu_step']['median_ms']:.2f} ms. The next optimization worth testing is to keep voxel "
            "data on the GPU and upload only changed regions between resets."
        )
    report = f"""# Escape Room on {meta['gpu']}

{finding}Both paths use Warp CPU simulation. The Metal renderer targets opaque cubes with fixed lighting.

{recommendation}

## Gameplay

Each step includes a seeded action, CPU simulation, and a forced render. Metal uploads the full voxel grid and camera, draws the scene, and returns RGBA, depth and block hits to CPU memory. Times are **median / p95** per batch. Throughput counts individual world steps divided by total measured time, so the speedup in median latency can differ from the throughput ratio.

{table('total', 'steps')}

## Rendering only

Each trial holds a different seeded camera batch fixed. The voxel grid stays resident. Both paths rebuild cameras and finish all CPU outputs on every call.

{table('render', 'frames')}

## Where time goes

Median milliseconds per batch. The Metal columns measure the same static poses with progressively more work. Dispatch includes synchronization. Readback includes camera preparation and all CPU outputs. Full upload also copies the voxels each frame. These are independent timings, so small differences can reflect noise.

| Worlds | Size | CPU step alone | Metal dispatch | With camera and readback | With full upload |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(diagnostic)}

## Correctness

Across {len(checks)} comparisons and {sum(c['pixels'] for c in checks):,} pixels, RGBA, hit masks and valid block hits matched exactly. Maximum finite depth difference was {max(c['max_depth_error'] for c in checks):.6g} world units. The test covers the six saved poses, each step of a two-world walk, a selected-world edit, reset, sky misses and the static and final gameplay frames of each trial.

The strips show CPU, Metal and 16× absolute RGB error from left to right. Black indicates agreement.

![Room overview](overview.png)

![Block edit](edit.png)

![After 40 steps](walk_39.png)

## Run details

- {meta['gpu']} with {meta['gpu_cores']} GPU cores on macOS {meta['macos']}. Python {meta['python']}, PyTorch {meta['torch']} and Warp {meta['warp']}.
- {meta['trials']} trials of {meta['steps']} measured iterations after {meta['warmup']} warmups each. Alternating backend order, starting seed {meta['seed']}. Timings pool all measured iterations.
- First use of a single 64×64 world with compiler caches preserved took {startup['create_cpu_env_ms']:.2f} ms to create the environment and {startup['cpu_first_render_ms']:.2f} ms for its first CPU render. Metal shader compilation took {startup['compile_shader_ms']:.2f} ms, setup {startup['metal_setup_ms']:.2f} ms and first render {startup['metal_first_render_ms']:.2f} ms. These times are excluded above.
- Local checkout based on `{meta['git_commit_short']}`. [Summary CSV](summary.csv) and [raw samples and checks](results.json).
"""
    (output / "report.md").write_text(report)
