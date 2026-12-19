#include <metal_stdlib>
using namespace metal;

// Match the CPU's operation order, including length(). A fused multiply-add
// can change which voxel a grazing ray enters, or drift over many DDA steps.
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

// Dense, non-sliding windows. The fastest varying voxel coordinate is Z.
// Face order follows engine.constants (positive then negative for each axis).
struct Hit {
    int3 cell;
    int block;
    int face;
    float distance;
};

inline Hit trace(device const uchar *voxels, int3 size, float3 eye, float3 ray) {
    constexpr float eps = 1e-8f;
    const Hit miss = {int3(0), 0, 0, INFINITY};
    float start = 0, end = float(size.x + size.y + size.z);
    int face = 4; // Default normal for a camera starting inside a solid voxel.
    for (int a = 0; a < 3; ++a) {
        if (abs(ray[a]) < eps) {
            if (eye[a] < 0 || eye[a] > size[a]) return miss;
            continue;
        }
        float inv = 1.0f / ray[a];
        float t0 = -eye[a] * inv, t1 = (size[a] - eye[a]) * inv;
        if (min(t0, t1) > start) {
            start = min(t0, t1);
            face = 2 * a + int(ray[a] > 0);
        }
        end = min(end, max(t0, t1));
    }
    if (start > 0) start += 1e-4f;
    if (start > end) return miss;

    float3 origin = eye + start * ray;
    int3 cell = int3(floor(origin));
    int3 step = select(int3(-1), int3(1), ray >= 0.0f);
    float limit = end - start;
    float3 boundary = float3(cell + max(step, int3(0)));
    float3 delta = select(float3(limit + 1), abs(1.0f / ray), abs(ray) > eps);
    float3 next = select(float3(limit + 1), (boundary - origin) / ray, abs(ray) > eps);
    float t = 0;
    // At most one crossing per grid plane, plus the initial and boundary cells.
    for (int i = 0; i < size.x + size.y + size.z + 3; ++i) {
        if (all(cell >= 0) && all(cell < size)) {
            int block = voxels[(cell.x * size.y + cell.y) * size.z + cell.z];
            if (block) return Hit{cell, block, face, start + t};
        }
        // Warp's DDA resolves ties in Z, Y, X order.
        int axis = next.z <= min(next.x, next.y) ? 2 : (next.y <= next.x ? 1 : 0);
        t = next[axis];
        if (t > limit) break;
        cell[axis] += step[axis];
        next[axis] += delta[axis];
        face = 2 * axis + int(step[axis] > 0);
    }
    return miss;
}

inline uchar3 shade(uchar3 texel, float3 light) {
    float3 c = float3(texel) / 255.0f;
    float3 linear = select(pow((c + 0.055f) / 1.055f, 2.4f), c / 12.92f, c <= 0.04045f);
    linear *= light;
    float3 rgb = select(1.055f * pow(linear, 1.0f / 2.4f) - 0.055f, 12.92f * linear, linear <= 0.0031308f);
    return uchar3(saturate(rgb) * 255.0f);
}

kernel void render(
    device const uchar *voxels, device const packed_float3 *camera,
    constant int4 &grid, constant float2 &plane,
    device const uchar4 *atlas, device const int *texture_ids,
    constant packed_float3 *lights, constant uchar4 &sky,
    device uchar4 *rgba, device float *depth, device int4 *hits,
    uint3 idx [[thread_position_in_grid]], uint3 dims [[threads_per_grid]])
{
    uint world = idx.z, pixel = (world * dims.y + idx.y) * dims.x + idx.x;
    float2 ndc = ((float2(idx.xy) + 0.5f) / float2(dims.xy)) * 2.0f - 1.0f;
    auto cam = camera + 4 * world;
    float3 eye = cam[0];
    float3 v = ndc.x * plane.x * float3(cam[2]) + ndc.y * plane.y * float3(cam[3]) + float3(cam[1]);
    float3 ray = v / precise::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    auto volume = voxels + world * grid.x * grid.y * grid.z;
    Hit hit = trace(volume, grid.xyz, eye, ray);
    hits[pixel] = int4(hit.block, hit.cell);
    depth[pixel] = hit.distance;
    if (!hit.block) {
        rgba[pixel] = sky;
        return;
    }

    float3 p = (eye - float3(hit.cell)) + ray * hit.distance;
    float2 uv = hit.face >= 4 ? p.xy : float2(hit.face < 2 ? p.y : p.x, 1.0f - p.z);
    int tile = texture_ids[hit.block * 6 + hit.face];
    int2 texel = min(int2(saturate(uv) * float(grid.w)), int2(grid.w - 1));
    uchar4 color = atlas[(tile * grid.w + texel.y) * grid.w + texel.x];
    rgba[pixel] = uchar4(shade(color.rgb, lights[hit.face]), 255);
}
