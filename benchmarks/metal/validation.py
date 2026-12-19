"""CPU reference checks and captured frames for the Metal benchmark."""
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from benchmarks.metal.renderer import MetalRenderer
from tests.render_golden_utils import (
    DEPTH_ATOL, DEPTH_RTOL, decode_array, load_render_goldens,
)
from warpcraft.engine.constants import BLOCK_PUSH_BLOCK
from warpcraft.engine.contracts import ACTION_TENSOR_WIDTH, ActionChannel, InteractAction, LocomotionAction, LookAction
from warpcraft.engine.world_content import edit_voxels
from warpcraft.env.escape_room import create_escape_room


def snapshot(env):
    frame = env.frame
    return tuple(t.numpy().copy() for t in (frame.rgba, frame.depth, frame.hit_block))


def compare(reference, candidate) -> dict:
    rgba, depth, hit = reference
    other_rgba, other_depth, other_hit = candidate
    valid = np.isfinite(depth)
    other_valid = np.isfinite(other_depth)
    common = valid & other_valid
    depth_error = np.abs(depth[common] - other_depth[common])
    # Only block ID is defined on misses. Coordinates may retain the previous frame.
    hit_error = (hit[..., 0] != other_hit[..., 0]) | (
        valid[..., 0] & (hit[..., 1:] != other_hit[..., 1:]).any(axis=-1)
    )
    return {
        "pixels": depth.size,
        "rgba_mismatches": int((rgba != other_rgba).any(axis=-1).sum()),
        "hit_mismatches": int(hit_error.sum()),
        "mask_mismatches": int((valid != other_valid).sum()),
        "depth_mismatches": int((~np.isclose(other_depth, depth, atol=DEPTH_ATOL, rtol=DEPTH_RTOL)).sum()),
        "max_depth_error": float(depth_error.max(initial=0)),
    }


def check(reference, candidate, name: str) -> dict:
    result = compare(reference, candidate)
    if any(value for key, value in result.items() if key.endswith("_mismatches")):
        raise AssertionError(f"{name} CPU/Metal discrepancy: {result}")
    return result


def save_comparison(path: Path, reference, candidate):
    """Write the first world's RGB buffers followed by 16x absolute RGB error."""
    cpu = reference[0][0, ..., :3]
    gpu = candidate[0][0, ..., :3]
    error = np.abs(cpu.astype(np.int16) - gpu) * 16
    strip = np.concatenate([cpu, gpu, error.clip(0, 255).astype(np.uint8)], axis=1)
    Image.fromarray(strip).save(path)


def save_overview(output: Path):
    """Show several lit block faces and the door from an oblique view."""
    with closing(create_escape_room(num_worlds=1, exec_mode=0, render_width=320, render_height=200)) as env:
        metal = MetalRenderer(env)
        env.player.pos[0] = torch.tensor([27.5, 28.5, 8.0])
        env.player.yaw[0] = 0.48
        env.player.pitch[0] = -0.1
        env.render(force=True)
        cpu = snapshot(env)
        metal.render()
        gpu = snapshot(env)
        check(cpu, gpu, "room overview")
        save_comparison(output / "overview.png", cpu, gpu)


def check_goldens() -> dict:
    suite = load_render_goldens()["suites"]["escape_room"]
    height, width = suite["render_size"]
    results = {}
    with closing(create_escape_room(num_worlds=1, auto_reset=False, exec_mode=0,
                                    render_width=width, render_height=height)) as env:
        metal = MetalRenderer(env)
        for sample in suite["samples"]:
            pose = sample["pose"]
            env.player.pos[0] = torch.tensor([pose["x"], pose["y"], pose["z"]])
            env.player.yaw[0] = pose["yaw"]
            env.player.pitch[0] = pose["pitch"]
            env.render(force=True)
            cpu = snapshot(env)
            np.testing.assert_array_equal(cpu[0][0], decode_array(sample["rgba"]))
            np.testing.assert_allclose(cpu[1][0], decode_array(sample["depth"]), atol=DEPTH_ATOL, rtol=DEPTH_RTOL)
            metal.render(static_voxels=True)
            results[sample["name"]] = check(cpu, snapshot(env), sample["name"])
    return results


def walk_actions(steps: int, worlds: int, seed: int) -> torch.Tensor:
    """Seeded Escape Room walk. Guarantee a real voxel edit on the first tick."""
    rng = np.random.default_rng(seed)
    actions = np.zeros((steps, worlds, ACTION_TENSOR_WIDTH), dtype=np.int32)
    actions[..., ActionChannel.LOCOMOTION] = rng.choice(
        [LocomotionAction.NOOP, LocomotionAction.FORWARD, LocomotionAction.BACKWARD,
         LocomotionAction.STRAFE_LEFT, LocomotionAction.STRAFE_RIGHT], (steps, worlds),
    )
    actions[..., ActionChannel.LOOK] = rng.choice(
        [LookAction.NOOP, LookAction.LOOK_LEFT, LookAction.LOOK_RIGHT], (steps, worlds),
    )
    actions[..., ActionChannel.INTERACT] = (rng.random((steps, worlds)) < 0.25) * InteractAction.BREAK_BLOCK
    actions[0] = 0
    actions[0, :, ActionChannel.INTERACT] = InteractAction.BREAK_BLOCK
    return torch.from_numpy(actions)


def start_walk(env):
    """Face a breakable wall near the door in the second chamber."""
    env.reset()
    env.player.pos[:] = torch.tensor([29.5, 36.5, 8.0])


def check_gameplay(actions, output: Path) -> dict:
    """Validate both renderers on the same live state at every step."""
    results = {}
    with closing(create_escape_room(num_worlds=actions.shape[1], exec_mode=0, auto_reset=True,
                                    render_width=192, render_height=144)) as env:
        metal = MetalRenderer(env)

        def compare_current(name, *, save=False):
            env.render(force=True)
            cpu = snapshot(env)
            metal.render()
            gpu = snapshot(env)
            if save:
                save_comparison(output / f"{name}.png", cpu, gpu)
            results[name] = check(cpu, gpu, name)
            return gpu[0]

        start_walk(env)
        before = compare_current("room", save=True)
        edit_voxels(env, [[29, 39, 9]], BLOCK_PUSH_BLOCK, world_indices=[0])
        edited = compare_current("edit", save=True)
        if np.array_equal(before[0], edited[0]) or not np.array_equal(before[1:], edited[1:]):
            raise AssertionError("Expected the edit to be visible only in world zero")
        start_walk(env)
        np.testing.assert_array_equal(before, compare_current("reset"))
        initial = env.world.voxels.clone()
        for i, action in enumerate(actions):
            env.episode.action.copy_(action)
            env.step()
            compare_current(f"walk_{i:02d}", save=i == len(actions) - 1)
        if torch.equal(initial, env.world.voxels):
            raise AssertionError("Walk did not change any voxels")
        # Exercise miss depth, alpha and sky color even though the room is enclosed.
        env.player.pos[:, 2] = 20
        env.player.pitch.fill_(1.2)
        sky = compare_current("sky")
        if sky[..., 3].any():
            raise AssertionError("Expected an unobstructed view of the sky")
    return results
