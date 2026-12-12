"""
Seamless procedural PBR texture synthesizer (512x512 tileable Albedo + Normal maps)
built purely with NumPy + Blender bpy.data.images.

Designed specifically to distinguish 4 core architectural PBR materials in both
Blender Cycles and WebGPU/WebGL2 ray tracers:
  1. Lime Plaster (石灰)        : ultra-matte (roughness 0.95, metallic 0.0), warm chalky stipple
  2. Raw Cement / Concrete (水泥): rough matte (roughness 0.82, metallic 0.0), formwork seams + aggregate grain
  3. Brushed Metal (金属)        : high metallic (0.85-0.92), low-mid roughness (0.26-0.38), directional brush
  4. Architectural Glass (玻璃)  : mirror-smooth (roughness 0.04-0.06), strong cool specular reflections
"""

import os
import bpy
import numpy as np


def _periodic_noise_2d(res, grid, seed):
    """Generate a seamlessly tileable 2D bilinear-interpolated value noise field in [0, 1]."""
    rng = np.random.default_rng(seed)
    base = rng.random((grid, grid), dtype=np.float32)

    coords = np.linspace(0.0, grid, res, endpoint=False, dtype=np.float32)
    i0 = np.floor(coords).astype(np.int32) % grid
    i1 = (i0 + 1) % grid
    f = coords - np.floor(coords)
    # Smoothstep fade
    u = f * f * (3.0 - 2.0 * f)

    v00 = base[np.ix_(i0, i0)]
    v01 = base[np.ix_(i0, i1)]
    v10 = base[np.ix_(i1, i0)]
    v11 = base[np.ix_(i1, i1)]

    ux = u[None, :]
    uy = u[:, None]
    top = v00 * (1.0 - ux) + v01 * ux
    bot = v10 * (1.0 - ux) + v11 * ux
    return top * (1.0 - uy) + bot * uy


def _fbm_tileable(res, octaves, seed):
    """Multi-octave tileable fractal noise normalized to [0, 1]."""
    acc = np.zeros((res, res), dtype=np.float32)
    amp = 1.0
    total_amp = 0.0
    for idx, freq in enumerate(octaves):
        acc += amp * _periodic_noise_2d(res, freq, seed + idx * 97)
        total_amp += amp
        amp *= 0.5
    acc /= max(total_amp, 1e-6)
    return acc


def _height_to_normal(height, strength=1.5):
    """Convert a tileable scalar height map [0, 1] into an OpenGL/glTF tangent-space normal map [0, 1]."""
    dx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    dy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(height, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len
    rgb = np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def _save_image_and_load(rgb_array, filepath, is_data=False):
    """Write a float32 (H, W, 3) array in [0, 1] to PNG via Blender and reload packed image."""
    h, w, _ = rgb_array.shape
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(rgb_array, 0.0, 1.0)

    img_name = os.path.basename(filepath)
    if img_name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[img_name])

    img = bpy.data.images.new(name=img_name, width=w, height=h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = 'Non-Color' if is_data else 'sRGB'
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = filepath
    img.file_format = 'PNG'
    img.save()
    img.pack()
    return img


def generate_pbr_texture_set(tex_dir, res=512):
    """
    Generate and pack all architectural PBR Albedo & Normal textures.
    Returns dict[name] -> bpy.types.Image.
    """
    os.makedirs(tex_dir, exist_ok=True)
    imgs = {}

    # -------------------------------------------------------------------------
    # 1. LIME PLASTER / WHITE STUCCO (石灰白灰涂料)
    # Warm chalky ivory-white, fine matte lime stipple + soft troweled clouding
    # -------------------------------------------------------------------------
    lime_macro = _fbm_tileable(res, [4, 8, 16], seed=101)
    lime_micro = _fbm_tileable(res, [32, 64, 128], seed=109)
    lime_h = 0.45 * lime_macro + 0.55 * lime_micro
    base_lime = np.array([0.87, 0.86, 0.83], dtype=np.float32)
    lime_var = (lime_h - 0.5) * 0.075
    lime_albedo = base_lime[None, None, :] + lime_var[:, :, None]
    lime_normal = _height_to_normal(lime_h, strength=1.8)
    imgs["lime_albedo"] = _save_image_and_load(lime_albedo, os.path.join(tex_dir, "lime_plaster_albedo.png"), False)
    imgs["lime_normal"] = _save_image_and_load(lime_normal, os.path.join(tex_dir, "lime_plaster_normal.png"), True)

    # -------------------------------------------------------------------------
    # 2. RAW ARCHITECTURAL CEMENT / CONCRETE (清水水泥混凝土)
    # Neutral cool gray with cast formwork seams, tie-rod dimples, coarse grain
    # -------------------------------------------------------------------------
    cem_macro = _fbm_tileable(res, [4, 8, 16, 32], seed=201)
    cem_grain = _fbm_tileable(res, [64, 128, 256], seed=211)
    # Subtle 4x4 concrete formwork panel joints & tie-cone dimples
    ys, xs = np.mgrid[0:res, 0:res]
    step = res // 4
    seam_x = ((xs % step) < 3) | ((xs % step) >= step - 1)
    seam_y = ((ys % step) < 3) | ((ys % step) >= step - 1)
    seam_mask = (seam_x | seam_y).astype(np.float32)

    # Subtle formwork tie-rod dots inside each panel
    px = (xs % step) / float(step)
    py = (ys % step) / float(step)
    dots = np.zeros((res, res), dtype=np.float32)
    for dx_c in (0.25, 0.75):
        for dy_c in (0.25, 0.75):
            r2 = (px - dx_c) ** 2 + (py - dy_c) ** 2
            dots = np.maximum(dots, np.clip(1.0 - r2 / (0.028 ** 2), 0.0, 1.0))

    cem_h = 0.50 * cem_macro + 0.50 * cem_grain - 0.30 * seam_mask - 0.22 * dots
    base_cem = np.array([0.52, 0.53, 0.52], dtype=np.float32)
    cem_albedo = (
        base_cem[None, None, :]
        + (cem_macro - 0.5)[:, :, None] * 0.14
        + (cem_grain - 0.5)[:, :, None] * 0.09
        - seam_mask[:, :, None] * 0.14
        - dots[:, :, None] * 0.09
    )
    cem_normal = _height_to_normal(cem_h, strength=3.4)
    imgs["cement_albedo"] = _save_image_and_load(cem_albedo, os.path.join(tex_dir, "cement_concrete_albedo.png"), False)
    imgs["cement_normal"] = _save_image_and_load(cem_normal, os.path.join(tex_dir, "cement_concrete_normal.png"), True)

    # -------------------------------------------------------------------------
    # 3. ROOF PRECAST CEMENT PAVER DECK (屋顶预制水泥砖板)
    # Crisp 8x8 square precast concrete roof tiles with clear expansion seams
    # -------------------------------------------------------------------------
    rstep = res // 8
    rseam = (((xs % rstep) < 3) | ((ys % rstep) < 3)).astype(np.float32)
    # Per-tile slight tonal variation
    rng_tile = np.random.default_rng(303)
    tile_tone = rng_tile.uniform(-0.045, 0.045, size=(8, 8)).astype(np.float32)
    tile_map = tile_tone[ys // rstep, xs // rstep]
    roof_noise = _fbm_tileable(res, [16, 64, 128], seed=307)
    roof_h = 0.60 * roof_noise - 0.40 * rseam + tile_map
    base_roof = np.array([0.61, 0.60, 0.57], dtype=np.float32)
    roof_albedo = (
        base_roof[None, None, :]
        + tile_map[:, :, None]
        + (roof_noise - 0.5)[:, :, None] * 0.08
        - rseam[:, :, None] * 0.18
    )
    roof_normal = _height_to_normal(roof_h, strength=3.0)
    imgs["roof_cement_albedo"] = _save_image_and_load(roof_albedo, os.path.join(tex_dir, "roof_cement_albedo.png"), False)
    imgs["roof_cement_normal"] = _save_image_and_load(roof_normal, os.path.join(tex_dir, "roof_cement_normal.png"), True)

    # -------------------------------------------------------------------------
    # 4. BRUSHED ANODIZED ALUMINUM METAL (竖向拉丝银灰铝合金格栅)
    # Fine vertical brushed streaks for metallic sun-shading louvers & cladding
    # -------------------------------------------------------------------------
    rng_m = np.random.default_rng(401)
    # Stretch noise strongly vertically to simulate directional brushed metal
    streaks_1d = rng_m.normal(0.0, 1.0, size=(1, res)).astype(np.float32)
    streaks = np.repeat(streaks_1d, res, axis=0)
    # Smooth slightly along Y while keeping high frequency along X
    fine_m = _fbm_tileable(res, [8, 32], seed=409)
    brush_h = 0.5 + 0.14 * np.clip(streaks, -2.5, 2.5) + 0.15 * (fine_m - 0.5)
    base_metal_silver = np.array([0.74, 0.76, 0.78], dtype=np.float32)
    metal_silver_albedo = base_metal_silver[None, None, :] + (brush_h - 0.5)[:, :, None] * 0.12
    metal_normal = _height_to_normal(brush_h, strength=1.4)
    imgs["metal_silver_albedo"] = _save_image_and_load(metal_silver_albedo, os.path.join(tex_dir, "metal_silver_albedo.png"), False)
    imgs["metal_normal"] = _save_image_and_load(metal_normal, os.path.join(tex_dir, "metal_brushed_normal.png"), True)

    # Dark anodized architectural metal (窗框、压顶、深灰钢结构)
    base_metal_dark = np.array([0.21, 0.23, 0.26], dtype=np.float32)
    metal_dark_albedo = base_metal_dark[None, None, :] + (brush_h - 0.5)[:, :, None] * 0.06
    imgs["metal_dark_albedo"] = _save_image_and_load(metal_dark_albedo, os.path.join(tex_dir, "metal_dark_albedo.png"), False)

    # -------------------------------------------------------------------------
    # 5. ARCHITECTURAL CURTAIN WALL GLASS (Low-E 镀膜反射幕墙玻璃)
    # Deep cool slate-blue glass with ultra-subtle interior curtain-panel depth
    # -------------------------------------------------------------------------
    gstep_x = res // 4
    gstep_y = res // 2
    gseam = (((xs % gstep_x) < 2) | ((ys % gstep_y) < 2)).astype(np.float32)
    gnoise = _fbm_tileable(res, [4, 8], seed=501)
    base_glass = np.array([0.13, 0.22, 0.30], dtype=np.float32)
    glass_albedo = (
        base_glass[None, None, :]
        + (gnoise - 0.5)[:, :, None] * 0.045
        - gseam[:, :, None] * 0.055
    )
    imgs["glass_curtain_albedo"] = _save_image_and_load(glass_albedo, os.path.join(tex_dir, "glass_curtain_albedo.png"), False)

    # -------------------------------------------------------------------------
    # 6. PLAZA GRANITE PAVING & ASPHALT ROAD (广场石材铺装 & 沥青路面)
    # -------------------------------------------------------------------------
    pstep = res // 8
    pseam = (((xs % pstep) < 2) | ((ys % pstep) < 2)).astype(np.float32)
    pnoise = _fbm_tileable(res, [16, 64, 128], seed=601)
    ptone = rng_tile.uniform(-0.035, 0.035, size=(8, 8)).astype(np.float32)[ys // pstep, xs // pstep]
    plaza_h = 0.55 * pnoise - 0.30 * pseam + ptone
    plaza_light_albedo = (
        np.array([0.74, 0.72, 0.68], dtype=np.float32)[None, None, :]
        + ptone[:, :, None]
        + (pnoise - 0.5)[:, :, None] * 0.07
        - pseam[:, :, None] * 0.11
    )
    plaza_normal = _height_to_normal(plaza_h, strength=2.2)
    imgs["plaza_light_albedo"] = _save_image_and_load(plaza_light_albedo, os.path.join(tex_dir, "plaza_stone_light_albedo.png"), False)
    imgs["plaza_normal"] = _save_image_and_load(plaza_normal, os.path.join(tex_dir, "plaza_stone_normal.png"), True)

    # Asphalt road aggregate
    asp_noise = _fbm_tileable(res, [8, 32, 128, 256], seed=701)
    asp_albedo = np.array([0.16, 0.17, 0.19], dtype=np.float32)[None, None, :] + (asp_noise - 0.5)[:, :, None] * 0.09
    asp_normal = _height_to_normal(asp_noise, strength=2.6)
    imgs["asphalt_albedo"] = _save_image_and_load(asp_albedo, os.path.join(tex_dir, "asphalt_albedo.png"), False)
    imgs["asphalt_normal"] = _save_image_and_load(asp_normal, os.path.join(tex_dir, "asphalt_normal.png"), True)

    return imgs
