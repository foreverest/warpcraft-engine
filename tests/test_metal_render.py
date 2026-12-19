"""Small regression tests for the optional Escape Room benchmark."""
from contextlib import closing

import numpy as np
from PIL import Image
import pytest
import torch

from benchmarks.benchmark_metal_render import summarize
from benchmarks.metal.renderer import MetalRenderer
from benchmarks.metal.validation import check, check_gameplay, check_goldens, snapshot, walk_actions
from warpcraft.engine.constants import BLOCK_STONE
from warpcraft.env.escape_room import create_escape_room

requires_metal = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires Apple Metal")


def test_benchmark_units():
    stats = summarize([[1_000_000, 3_000_000], [2_000_000, 2_000_000]], 16)
    assert stats["median_ms"] == 2
    assert stats["p95_ms"] == pytest.approx(2.85)
    assert stats["batches_per_second"] == 500
    assert stats["worlds_per_second"] == 8000


@requires_metal
def test_escape_room_goldens():
    assert check_goldens()


@requires_metal
def test_escape_room_trajectory(tmp_path):
    checks = check_gameplay(walk_actions(12, 2, 42), tmp_path)
    assert "reset" in checks and "walk_11" in checks
    with Image.open(tmp_path / "edit.png") as frame:
        cpu, metal, diff = np.split(np.asarray(frame), 3, axis=1)
        np.testing.assert_array_equal(cpu, metal)
        assert not diff.any()


@requires_metal
def test_textured_room_and_outside_camera(tmp_path, monkeypatch):
    # A non-uniform tile exercises UVs that the stock palette cannot distinguish.
    directory = tmp_path / "blocks" / "escape_room"
    directory.mkdir(parents=True)
    y, x = np.indices((128, 128))
    tile = np.stack([x // 32 * 64, y // 32 * 64, x * 0 + 180], axis=-1).astype(np.uint8)
    Image.fromarray(tile).save(directory / f"{BLOCK_STONE}.png")
    monkeypatch.setenv("WARPCRAFT_ASSET_DIR", str(tmp_path))
    with closing(create_escape_room(num_worlds=2, exec_mode=0, render_width=63, render_height=41)) as env:
        renderer = MetalRenderer(env)
        env.player.pos[1, 1] = -3.5
        env.player.yaw[0] = 0.27
        env.render(force=True)
        cpu = snapshot(env)
        assert np.unique(cpu[0][..., :3].reshape(-1, 3), axis=0).shape[0] >= 16
        env.frame.rgba.zero_()
        env.frame.depth.fill_(float("nan"))
        env.frame.hit_block.fill_(-1)
        renderer.render()
        check(cpu, snapshot(env), "textured")
