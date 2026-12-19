"""A synchronous render(force=True) equivalent for stock, CPU Escape Room."""
from functools import cache
from pathlib import Path

import torch
import warp as wp

from warpcraft.engine import render_kernels as rk
from warpcraft.engine.camera_kernels import build_camera_basis_kernel
from warpcraft.engine.contracts import DrawType
from warpcraft.engine.kernel_components import make_camera_basis
from warpcraft.engine.render_pipeline import _linear_to_srgb_u8_py
from warpcraft.engine.runtime_policy import LightingMode
from warpcraft.engine.texture_atlas import TEXTURE_SIZE, complete_atlas_with_solid_colors


@cache
def compile_renderer():
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        raise RuntimeError("Run on an MPS-enabled Mac with torch.mps.compile_shader available.")
    return torch.mps.compile_shader(Path(__file__).with_name("escape_room.metal").read_text())


def _day_lights() -> torch.Tensor:
    # In Escape Room the two directional lights and ambient term are constant.
    # Evaluate the diffuse factors once for the six axis-aligned normals.
    normals = torch.eye(3).repeat_interleave(2, dim=0)
    normals[1::2].neg_()
    lights = torch.full((6, 3), rk.DAY_NIGHT_AMBIENT_MAX)
    for name in ("KEY", "FILL"):
        direction = torch.tensor([getattr(rk, f"{name}_LIGHT_DIR_{a}") for a in "XYZ"])
        color = torch.tensor([getattr(rk, f"{name}_LIGHT_RGB_LINEAR_{c}") for c in "RGB"])
        lights += (normals @ -direction).clamp_min(0)[:, None] * color * getattr(rk, f"{name}_LIGHT_INTENSITY")
    return lights


class MetalRenderer:
    """Own reusable GPU storage. The environment owns the CPU inputs and outputs."""

    def __init__(self, env):
        if (env.env_name != "escape_room" or env.exec_mode != 0 or env.sliding.sliding_enabled.any()
                or env.lighting_mode != LightingMode.LIT or env.time_of_day is not None
                or env.point_light is not None or env.enable_cave_lighting or env.render_gamma != 1):
            raise ValueError("Only stock, fixed-light Escape Room with CPU simulation is supported")
        if (tuple(env.world.voxels.shape[1:]) != tuple(env.window_shape)
                or not env.world.voxels.is_contiguous()
                or (env.materials.drawtype[env.world.source_world.unique().long()] != DrawType.CUBE).any()):
            raise ValueError("Expected a dense Escape Room containing only opaque cubes")
        self.env = env
        self.kernel = compile_renderer().render
        self.threads = (env.render_width, env.render_height, env.num_worlds)
        indices = torch.arange(env.num_worlds, dtype=torch.int32)
        self.basis_inputs = [
            wp.from_torch(indices), env.player_camera_input(indices), make_camera_basis(env.bindings.camera),
            float(env.movement.eye_height), float(env.movement.camera_forward_offset),
        ]
        self.camera = torch.empty((env.num_worlds, 4, 3))
        self.camera_gpu = torch.empty_like(self.camera, device="mps")
        self.voxels = env.world.voxels.to("mps")
        tables = env.material_tables
        atlas, ids = complete_atlas_with_solid_colors(
            tables.face_colors, tables.texture_atlas_rgba, tables.face_texture_index,
        )
        sky = [_linear_to_srgb_u8_py(c) for c in (rk.SKY_DAY_R, rk.SKY_DAY_G, rk.SKY_DAY_B)]
        self.frames = (env.frame.rgba, env.frame.depth, env.frame.hit_block)
        self.outputs = tuple(torch.empty_like(t, device="mps") for t in self.frames)
        self.args = (
            self.voxels, self.camera_gpu,
            torch.tensor((*env.window_shape, TEXTURE_SIZE), dtype=torch.int32, device="mps"),
            torch.tensor([env.camera_plane_w, env.camera_plane_h], dtype=torch.float32, device="mps"),
            torch.from_numpy(atlas).to("mps"), torch.from_numpy(ids).to("mps"),
            _day_lights().to("mps"), torch.tensor([*sky, 0], dtype=torch.uint8, device="mps"),
            *self.outputs,
        )

    def dispatch_resident(self):
        """Enqueue just the pixel work on the most recently uploaded inputs."""
        self.kernel(*self.args, threads=self.threads)

    def render(self, *, static_voxels: bool = False):
        """Render every world and finish all CPU readbacks before returning.

        Only pass static_voxels=True when no simulation or edits have occurred
        since the initial upload or last full render.
        """
        env = self.env
        wp.launch(build_camera_basis_kernel, dim=env.num_worlds, inputs=self.basis_inputs, device="cpu")
        c = env.camera
        torch.stack((c.eye, c.forward, c.right, c.up), dim=1, out=self.camera)
        self.camera_gpu.copy_(self.camera, non_blocking=True)
        if not static_voxels:
            self.voxels.copy_(env.world.voxels, non_blocking=True)
        self.dispatch_resident()
        for dst, src in zip(self.frames, self.outputs):
            dst.copy_(src, non_blocking=True)
        torch.mps.synchronize()
        env.episode.render_dirty.zero_()
