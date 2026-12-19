# Escape Room Metal prototype

Run from the repository root on an Apple silicon Mac with the project's PyTorch and Warp dependencies installed. PyTorch must have access to the GPU. The existing engine execution modes and viewer stay unchanged.

```sh
uv run python benchmarks/benchmark_metal_render.py
```

The default matrix compares one world at 32, 64, 256 and 512 pixels square, batches of 16, 64 and 256 worlds at 64 pixels square, and 256 worlds at 32 pixels square. For a quick check use

```sh
uv run python benchmarks/benchmark_metal_render.py --case 1x64 --case 16x64 --steps 5 --warmup 2 --trials 2 --output logdir/metal-smoke
uv run python -m pytest -q tests/test_metal_render.py
```

Use the stock Escape Room palette for the benchmark. Custom block textures in an asset pack can invalidate the saved reference frames. The driver checks these references before timing, then compares the CPU and Metal frame buffers on movement, voxel edits, resets and sky misses. A mismatch fails the run. Metal-specific tests skip on machines without MPS.

## Interpreting results

Open `logdir/metal-benchmark/report.md` after a full run. The folder also contains PNG comparisons, `summary.csv` and `results.json`. The JSON stores per-call nanoseconds grouped by trial. Each call completes a whole batch. The number of individual frames or environment steps per second includes the batch multiplier.

- `cpu_render` and `metal_render` repeat seeded random poses with the voxel grid resident. Both include camera construction and finished CPU frame buffers.
- `cpu_total` and `metal_total` replay the same CPU walk and force every frame, including unchanged worlds. The walk starts near a wall, breaks a block and then uses seeded movement, look and 25% break attempts. Metal transfers all live voxels on every step. `cpu_step` runs the walk alone.
- `metal_dispatch` times just the resident pixel kernel with synchronization. `metal_full_upload` repeats the static render with voxel transfers enabled. These diagnostics use the same poses as the render-only test. GPU scheduling can vary between loops.

The Metal renderer supports the stock dense room with opaque cubes, fixed daylight and player cameras. It assumes runtime edits keep this material set. It reuses the CPU Warp camera basis, performs voxel traversal and shading in Metal, and copies RGBA, depth and block hits back into the existing CPU tensors. The static-voxel fast path is valid only while the volume remains unchanged.
