"""
Parametric Blender 5.x PBR architectural modeling script for the Tech Innovation Campus Park.

Upgraded PBR & Architectural Detailing Edition:
  - True PBR material separation across 4 distinct tactile architectural material families:
      1. Glass (玻璃)          : mirror-smooth Low-E reflective curtain wall & canopy glass
      2. Metal (金属)          : brushed silver aluminum vertical louvers, champagne brise-soleil
                                 slats, gunmetal window mullions/copings, galvanized HVAC steel
      3. Cement/Concrete (水泥) : raw cast-in-place concrete reveals/sills/plinths & precast roof tiles
      4. Lime/Stucco (石灰)     : ultra-matte chalky white lime-plaster spandrel bands & parapets
  - Deeply recessed exterior window bays (~0.95m reveal) with real cement sills, dark metallic
    window mullions/transoms, dense vertical aluminum sun-shading fins, and high-density
    vertical metal louver (brise-soleil) screen zones.
  - Detailed rooftops: metallic parapet copings, gridded concrete paver decks, concrete maintenance
    walkways, elevator penthouses, louvered HVAC chiller yards with fan shrouds & ducts,
    tilted solar PV racks, and podium terrace pergolas.

Run via:
  blender --background --python blender/build_campus.py
"""

import math
import os
import sys
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from pbr_textures import generate_pbr_texture_set

# =============================================================================
# PATHS & CONFIGURATION
# =============================================================================

PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
PARTS_DIR = os.path.join(MODELS_DIR, "parts")
TEX_DIR = os.path.join(SCRIPT_DIR, "textures")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PARTS_DIR, exist_ok=True)
os.makedirs(TEX_DIR, exist_ok=True)

BLEND_OUT = os.path.join(SCRIPT_DIR, "campus_park.blend")
PREVIEW_MAIN = os.path.join(SCRIPT_DIR, "preview_aerial.png")
PREVIEW_ALT = os.path.join(SCRIPT_DIR, "preview_overview_alt.png")
PREVIEW_CLOSEUP = os.path.join(SCRIPT_DIR, "preview_closeup_facade.png")
GLB_MASTER = os.path.join(MODELS_DIR, "campus_park.glb")

RENDER_PREVIEWS = os.environ.get("SKIP_RENDER", "0") != "1"
EXPORT_GLTF = os.environ.get("SKIP_EXPORT", "0") != "1"


# =============================================================================
# SCENE RESET & FULL PBR MATERIAL LIBRARY
# =============================================================================

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_pbr_material(
    name,
    base_color=(0.8, 0.8, 0.8),
    roughness=0.75,
    metallic=0.0,
    albedo_img=None,
    normal_img=None,
    normal_strength=0.65,
    coat_weight=0.0,
    coat_roughness=0.04,
):
    """
    Create a Principled BSDF material optimized for BOTH Blender Cycles and glTF 2.0 -> WebGPU RT:
      - Uses optional packed tileable BaseColor & Normal PNG maps.
      - Keeps Roughness & Metallic as clean scalar factors so glTF exports exact
        roughnessFactor & metallicFactor for WebGPUScenePacker!
    """
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic

    if "Coat Weight" in bsdf.inputs and coat_weight > 0.0:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness

    if albedo_img is not None:
        tex_col = nt.nodes.new("ShaderNodeTexImage")
        tex_col.image = albedo_img
        tex_col.location = (-360, 260)
        nt.links.new(tex_col.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)

    if normal_img is not None:
        tex_nrm = nt.nodes.new("ShaderNodeTexImage")
        tex_nrm.image = normal_img
        tex_nrm.location = (-560, -160)
        nrm_node = nt.nodes.new("ShaderNodeNormalMap")
        nrm_node.inputs["Strength"].default_value = normal_strength
        nrm_node.location = (-260, -160)
        nt.links.new(tex_nrm.outputs["Color"], nrm_node.inputs["Color"])
        nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def create_materials():
    """
    Build the PBR material library with crystal-clear physical distinction between:
      - Lime Plaster (石灰): roughness=0.95, metallic=0.0, warm chalky stucco texture
      - Cement/Concrete (水泥): roughness=0.82-0.84, metallic=0.0, cool raw concrete with seams/grain
      - Brushed Metals (金属): roughness=0.24-0.36, metallic=0.86-0.93, directional brushed sheen
      - Architectural Glass (玻璃): roughness=0.04-0.05, metallic=0.68 + clearcoat, mirror-crisp reflections
    """
    tex = generate_pbr_texture_set(TEX_DIR, res=512)

    return {
        # --- 1. LIME / STUCCO PLASTER (石灰/白灰质感: 极哑光粉质暖白) ---
        "LimePlaster": make_pbr_material(
            "LimePlaster",
            roughness=0.95, metallic=0.00,
            albedo_img=tex["lime_albedo"], normal_img=tex["lime_normal"], normal_strength=0.55,
        ),

        # --- 2. RAW CEMENT / CONCRETE (水泥/清水混凝土质感: 冷灰粗粝带分缝) ---
        "ConcreteCement": make_pbr_material(
            "ConcreteCement",
            roughness=0.82, metallic=0.00,
            albedo_img=tex["cement_albedo"], normal_img=tex["cement_normal"], normal_strength=0.85,
        ),
        "RoofDeckConcrete": make_pbr_material(
            "RoofDeckConcrete",
            roughness=0.84, metallic=0.00,
            albedo_img=tex["roof_cement_albedo"], normal_img=tex["roof_cement_normal"], normal_strength=0.80,
        ),
        "RoofGridSeam": make_pbr_material(
            "RoofGridSeam",
            base_color=(0.24, 0.25, 0.27), roughness=0.86, metallic=0.00,
            normal_img=tex["cement_normal"], normal_strength=0.50,
        ),

        # --- 3. ARCHITECTURAL METALS (金属质感: 强金属度+拉丝光泽) ---
        "MetalSilverLouver": make_pbr_material(
            "MetalSilverLouver",
            roughness=0.25, metallic=0.92,
            albedo_img=tex["metal_silver_albedo"], normal_img=tex["metal_normal"], normal_strength=0.35,
        ),
        "MetalChampagne": make_pbr_material(
            "MetalChampagne",
            base_color=(0.74, 0.67, 0.56), roughness=0.27, metallic=0.92,
            normal_img=tex["metal_normal"], normal_strength=0.35,
        ),
        "MetalDarkFrame": make_pbr_material(
            "MetalDarkFrame",
            roughness=0.30, metallic=0.88,
            albedo_img=tex["metal_dark_albedo"], normal_img=tex["metal_normal"], normal_strength=0.30,
        ),
        "MetalGalvanized": make_pbr_material(
            "MetalGalvanized",
            base_color=(0.60, 0.63, 0.66), roughness=0.36, metallic=0.86,
            normal_img=tex["metal_normal"], normal_strength=0.45,
        ),

        # --- 4. ARCHITECTURAL GLASS (玻璃质感: 极低粗糙度镜面反射) ---
        "CurtainGlass": make_pbr_material(
            "CurtainGlass",
            roughness=0.04, metallic=0.68,
            albedo_img=tex["glass_curtain_albedo"],
            coat_weight=1.0, coat_roughness=0.02,
        ),
        "AtriumGlass": make_pbr_material(
            "AtriumGlass",
            base_color=(0.08, 0.16, 0.22), roughness=0.05, metallic=0.64,
            coat_weight=1.0, coat_roughness=0.02,
        ),
        "CanopyGlass": make_pbr_material(
            "CanopyGlass",
            base_color=(0.34, 0.50, 0.60), roughness=0.05, metallic=0.55,
            coat_weight=1.0, coat_roughness=0.02,
        ),
        "RoofSolarPanel": make_pbr_material(
            "RoofSolarPanel",
            base_color=(0.04, 0.08, 0.17), roughness=0.09, metallic=0.62,
            coat_weight=0.8, coat_roughness=0.03,
        ),

        # --- 5. SITE HARDSCAPE, PAVING & ROADS ---
        "PlazaPavingLight": make_pbr_material(
            "PlazaPavingLight",
            roughness=0.78, metallic=0.00,
            albedo_img=tex["plaza_light_albedo"], normal_img=tex["plaza_normal"], normal_strength=0.55,
        ),
        "PlazaPavingBand": make_pbr_material(
            "PlazaPavingBand",
            base_color=(0.40, 0.40, 0.38), roughness=0.82, metallic=0.00,
            normal_img=tex["plaza_normal"], normal_strength=0.50,
        ),
        "JoggingTrackRed": make_pbr_material(
            "JoggingTrackRed",
            base_color=(0.56, 0.17, 0.15), roughness=0.78, metallic=0.00,
        ),
        "TerrainLawn": make_pbr_material(
            "TerrainLawn",
            base_color=(0.17, 0.30, 0.13), roughness=0.94, metallic=0.00,
        ),
        "PlanterTerrace": make_pbr_material(
            "PlanterTerrace",
            base_color=(0.15, 0.26, 0.11), roughness=0.94, metallic=0.00,
        ),
        "AsphaltRoad": make_pbr_material(
            "AsphaltRoad",
            roughness=0.88, metallic=0.00,
            albedo_img=tex["asphalt_albedo"], normal_img=tex["asphalt_normal"], normal_strength=0.70,
        ),
        "RoadMarking": make_pbr_material(
            "RoadMarking",
            base_color=(0.86, 0.86, 0.84), roughness=0.76, metallic=0.00,
        ),
        "ParkingBlue": make_pbr_material(
            "ParkingBlue",
            base_color=(0.15, 0.39, 0.68), roughness=0.76, metallic=0.00,
        ),
        "SidewalkCurb": make_pbr_material(
            "SidewalkCurb",
            base_color=(0.56, 0.56, 0.54), roughness=0.84, metallic=0.00,
            normal_img=tex["cement_normal"], normal_strength=0.45,
        ),
        "SunkenVoid": make_pbr_material(
            "SunkenVoid",
            base_color=(0.05, 0.06, 0.07), roughness=0.95, metallic=0.00,
        ),
        "WoodPavilion": make_pbr_material(
            "WoodPavilion",
            base_color=(0.34, 0.21, 0.12), roughness=0.72, metallic=0.00,
        ),

        # --- 6. BUILDING-SPECIFIC POWDER-COATED METAL ACCENTS ---
        "AccentBlue":   make_pbr_material("AccentBlue",   (0.10, 0.26, 0.58), roughness=0.36, metallic=0.65),
        "AccentOrange": make_pbr_material("AccentOrange", (0.58, 0.24, 0.11), roughness=0.38, metallic=0.60),
        "AccentYellow": make_pbr_material("AccentYellow", (0.74, 0.54, 0.14), roughness=0.36, metallic=0.65),
        "AccentRed":    make_pbr_material("AccentRed",    (0.62, 0.12, 0.12), roughness=0.36, metallic=0.65),
        "AccentGreen":  make_pbr_material("AccentGreen",  (0.11, 0.44, 0.24), roughness=0.36, metallic=0.65),
    }


# =============================================================================
# GEOMETRY BUILDER (MATERIAL-BUCKETED BMESH FOR CLEAN GLTF & ZERO Z-FIGHTING)
# =============================================================================

class MeshBucketBuilder:
    def __init__(self, mats, collection):
        self.mats = mats
        self.collection = collection
        self.buckets = {}

    def _bm(self, mat_name):
        if mat_name not in self.buckets:
            self.buckets[mat_name] = bmesh.new()
        return self.buckets[mat_name]

    def add_box(self, mat_name, center, size, transform=None):
        sx, sy, sz = size
        if sx <= 1e-5 or sy <= 1e-5 or sz <= 1e-5:
            return
        bm = self._bm(mat_name)
        mat_local = Matrix.Translation(Vector(center)) @ Matrix.Diagonal((sx, sy, sz, 1.0))
        mat = (transform @ mat_local) if transform is not None else mat_local
        bmesh.ops.create_cube(bm, size=1.0, matrix=mat)

    def add_rotated_box(self, mat_name, center, size, rot_euler_deg, transform=None):
        """Add a locally rotated box (e.g. tilted solar panels or angled louvers)."""
        sx, sy, sz = size
        if sx <= 1e-5 or sy <= 1e-5 or sz <= 1e-5:
            return
        bm = self._bm(mat_name)
        rx, ry, rz = (math.radians(a) for a in rot_euler_deg)
        rot_m = Euler((rx, ry, rz), 'XYZ').to_matrix().to_4x4()
        mat_local = Matrix.Translation(Vector(center)) @ rot_m @ Matrix.Diagonal((sx, sy, sz, 1.0))
        mat = (transform @ mat_local) if transform is not None else mat_local
        bmesh.ops.create_cube(bm, size=1.0, matrix=mat)

    def add_cylinder(self, mat_name, p0, p1, radius, segments=12, transform=None):
        v0 = Vector(p0)
        v1 = Vector(p1)
        vec = v1 - v0
        length = vec.length
        if length <= 1e-5 or radius <= 1e-5:
            return
        mid = (v0 + v1) * 0.5
        quat = Vector((0, 0, 1)).rotation_difference(vec.normalized())
        mat_local = Matrix.Translation(mid) @ quat.to_matrix().to_4x4()
        mat = (transform @ mat_local) if transform is not None else mat_local
        bm = self._bm(mat_name)
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=segments,
            radius1=radius,
            radius2=radius,
            depth=length,
            matrix=mat,
        )

    def add_extruded_polygon(self, mat_name, pts_2d, z0, z1, transform=None):
        if len(pts_2d) < 3 or abs(z1 - z0) <= 1e-5:
            return
        clean = []
        for p in pts_2d:
            if not clean or (p[0] - clean[-1][0]) ** 2 + (p[1] - clean[-1][1]) ** 2 > 1e-4:
                clean.append(p)
        if len(clean) >= 2 and (clean[0][0] - clean[-1][0]) ** 2 + (clean[0][1] - clean[-1][1]) ** 2 <= 1e-4:
            clean.pop()
        if len(clean) < 3:
            return
        n = len(clean)
        area = sum(clean[i][0] * clean[(i + 1) % n][1] - clean[(i + 1) % n][0] * clean[i][1] for i in range(n))
        if area < 0:
            clean = list(reversed(clean))

        bm = self._bm(mat_name)
        bot_verts, top_verts = [], []
        for x, y in clean:
            p_bot = Vector((x, y, z0))
            p_top = Vector((x, y, z1))
            if transform is not None:
                p_bot = transform @ p_bot
                p_top = transform @ p_top
            bot_verts.append(bm.verts.new(p_bot))
            top_verts.append(bm.verts.new(p_top))

        try:
            bm.faces.new(list(reversed(bot_verts)))
        except ValueError:
            pass
        try:
            bm.faces.new(top_verts)
        except ValueError:
            pass
        for i in range(n):
            j = (i + 1) % n
            try:
                bm.faces.new([bot_verts[i], bot_verts[j], top_verts[j], top_verts[i]])
            except ValueError:
                pass

    def add_ribbon(self, mat_name, centerline_pts, half_width, z0, z1, closed=False, transform=None):
        raw = [Vector((p[0], p[1], p[2] if len(p) > 2 else 0.0)) for p in centerline_pts]
        pts = []
        for p in raw:
            if not pts or (p - pts[-1]).length > 0.05:
                pts.append(p)
        if closed and len(pts) >= 2 and (pts[0] - pts[-1]).length <= 0.05:
            pts.pop()
        n = len(pts)
        if n < 2:
            return

        left_pts, right_pts = [], []
        for i in range(n):
            if closed:
                t1 = pts[i] - pts[(i - 1) % n]
                t2 = pts[(i + 1) % n] - pts[i]
                t1.z = 0.0; t2.z = 0.0
                if t1.length > 1e-6: t1.normalize()
                if t2.length > 1e-6: t2.normalize()
                n1 = Vector((-t1.y, t1.x, 0.0))
                n2 = Vector((-t2.y, t2.x, 0.0))
                miter = n1 + n2
                if miter.length < 1e-5:
                    miter = n1
                else:
                    miter.normalize()
                    denom = max(0.55, miter.dot(n1))
                    miter = miter * (1.0 / denom)
            else:
                if i == 0:
                    t = pts[1] - pts[0]; t.z = 0.0; t.normalize()
                    miter = Vector((-t.y, t.x, 0.0))
                elif i == n - 1:
                    t = pts[-1] - pts[-2]; t.z = 0.0; t.normalize()
                    miter = Vector((-t.y, t.x, 0.0))
                else:
                    t1 = pts[i] - pts[i - 1]
                    t2 = pts[i + 1] - pts[i]
                    t1.z = 0.0; t2.z = 0.0
                    if t1.length > 1e-6: t1.normalize()
                    if t2.length > 1e-6: t2.normalize()
                    n1 = Vector((-t1.y, t1.x, 0.0))
                    n2 = Vector((-t2.y, t2.x, 0.0))
                    miter = n1 + n2
                    if miter.length < 1e-5:
                        miter = n1
                    else:
                        miter.normalize()
                        denom = max(0.55, miter.dot(n1))
                        miter = miter * (1.0 / denom)

            left_pts.append(pts[i] + miter * half_width)
            right_pts.append(pts[i] - miter * half_width)

        bm = self._bm(mat_name)
        seg_count = n if closed else (n - 1)
        v_bl, v_br, v_tl, v_tr = [], [], [], []
        for i in range(n):
            pl_b = Vector((left_pts[i].x, left_pts[i].y, left_pts[i].z + z0))
            pr_b = Vector((right_pts[i].x, right_pts[i].y, right_pts[i].z + z0))
            pl_t = Vector((left_pts[i].x, left_pts[i].y, left_pts[i].z + z1))
            pr_t = Vector((right_pts[i].x, right_pts[i].y, right_pts[i].z + z1))
            if transform is not None:
                pl_b = transform @ pl_b
                pr_b = transform @ pr_b
                pl_t = transform @ pl_t
                pr_t = transform @ pr_t
            v_bl.append(bm.verts.new(pl_b))
            v_br.append(bm.verts.new(pr_b))
            v_tl.append(bm.verts.new(pl_t))
            v_tr.append(bm.verts.new(pr_t))

        for i in range(seg_count):
            j = (i + 1) % n
            e1 = v_tr[j].co - v_tr[i].co
            e2 = v_tl[i].co - v_tr[i].co
            top_normal_z = e1.cross(e2).z
            try:
                if top_normal_z >= 0:
                    bm.faces.new([v_tr[i], v_tr[j], v_tl[j], v_tl[i]])
                    bm.faces.new([v_bl[i], v_bl[j], v_br[j], v_br[i]])
                    bm.faces.new([v_tl[i], v_tl[j], v_bl[j], v_bl[i]])
                    bm.faces.new([v_br[i], v_br[j], v_tr[j], v_tr[i]])
                else:
                    bm.faces.new([v_tl[i], v_tl[j], v_tr[j], v_tr[i]])
                    bm.faces.new([v_br[i], v_br[j], v_bl[j], v_bl[i]])
                    bm.faces.new([v_bl[i], v_bl[j], v_tl[j], v_tl[i]])
                    bm.faces.new([v_tr[i], v_tr[j], v_br[j], v_br[i]])
            except ValueError:
                pass

        if not closed:
            try:
                bm.faces.new([v_bl[0], v_br[0], v_tr[0], v_tl[0]])
                bm.faces.new([v_br[-1], v_bl[-1], v_tl[-1], v_tr[-1]])
            except ValueError:
                pass

    def add_mound(self, mat_name, pts_2d, base_z, peak_height, center_override=None, rings=5):
        clean = []
        for p in pts_2d:
            if not clean or (p[0] - clean[-1][0]) ** 2 + (p[1] - clean[-1][1]) ** 2 > 1e-3:
                clean.append(p)
        if len(clean) >= 2 and (clean[0][0] - clean[-1][0]) ** 2 + (clean[0][1] - clean[-1][1]) ** 2 <= 1e-3:
            clean.pop()
        n = len(clean)
        if n < 3:
            return
        area = sum(clean[i][0] * clean[(i + 1) % n][1] - clean[(i + 1) % n][0] * clean[i][1] for i in range(n))
        if area < 0:
            clean = list(reversed(clean))

        if center_override is not None:
            cx, cy = center_override
        else:
            cx = sum(p[0] for p in clean) / n
            cy = sum(p[1] for p in clean) / n

        bm = self._bm(mat_name)
        ring_verts = []
        for r in range(rings):
            t = r / float(rings)
            scale = 1.0 - t
            h = peak_height * math.sin(t * math.pi * 0.5)
            z = base_z + h
            rv = []
            for x, y in clean:
                px = cx + (x - cx) * scale
                py = cy + (y - cy) * scale
                rv.append(bm.verts.new(Vector((px, py, z))))
            ring_verts.append(rv)

        apex = bm.verts.new(Vector((cx, cy, base_z + peak_height)))
        for r in range(rings - 1):
            r0, r1 = ring_verts[r], ring_verts[r + 1]
            for i in range(n):
                j = (i + 1) % n
                try:
                    bm.faces.new([r0[i], r0[j], r1[j], r1[i]])
                except ValueError:
                    pass
        inner = ring_verts[-1]
        for i in range(n):
            j = (i + 1) % n
            try:
                bm.faces.new([inner[i], inner[j], apex])
            except ValueError:
                pass
        skirt = [bm.verts.new(Vector((x, y, base_z - 0.18))) for x, y in clean]
        outer = ring_verts[0]
        for i in range(n):
            j = (i + 1) % n
            try:
                bm.faces.new([skirt[i], skirt[j], outer[j], outer[i]])
            except ValueError:
                pass

    def finalize(self, prefix):
        created = []
        for mat_name, bm in self.buckets.items():
            if len(bm.verts) == 0:
                bm.free()
                continue
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            uv_layer = bm.loops.layers.uv.verify()
            # Clean world-scale architectural box UVs (1 UV tile = 10m; brushed metal scaled tighter)
            uv_scale = 0.25 if mat_name.startswith("Metal") else 0.10
            for face in bm.faces:
                n = face.normal
                ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
                for loop in face.loops:
                    co = loop.vert.co
                    if az >= ax and az >= ay:
                        u, v = co.x * uv_scale, co.y * uv_scale
                    elif ax >= ay:
                        u, v = co.y * uv_scale, co.z * uv_scale
                    else:
                        u, v = co.x * uv_scale, co.z * uv_scale
                    loop[uv_layer].uv = (u, v)

            mesh = bpy.data.meshes.new(f"{prefix}_{mat_name}_Mesh")
            bm.to_mesh(mesh)
            bm.free()
            mesh.materials.append(self.mats[mat_name])

            obj = bpy.data.objects.new(f"{prefix}_{mat_name}", mesh)
            self.collection.objects.link(obj)
            created.append(obj)
        return created


# =============================================================================
# SPLINE HELPERS
# =============================================================================

def sample_catmull_rom(pts, samples_per_seg=8, closed=False):
    n = len(pts)
    if n < 3:
        return list(pts)
    out = []
    segs = n if closed else (n - 1)
    for i in range(segs):
        if closed:
            p0 = pts[(i - 1) % n]
            p1 = pts[i % n]
            p2 = pts[(i + 1) % n]
            p3 = pts[(i + 2) % n]
        else:
            p0 = pts[max(0, i - 1)]
            p1 = pts[i]
            p2 = pts[min(n - 1, i + 1)]
            p3 = pts[min(n - 1, i + 2)]
        for s in range(samples_per_seg):
            t = s / float(samples_per_seg)
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    if not closed:
        out.append(pts[-1])
    return out


# =============================================================================
# ARCHITECTURAL COURTYARD BUILDING GENERATOR (DEEP WINDOWS + LOUVERS + ROOFTOPS)
# =============================================================================

def add_hollow_ring_slab(builder, mat_name, W, D, CW, CD, z_center, height, transform, inset=0.0):
    ow = W - 2.0 * inset
    od = D - 2.0 * inset
    if ow <= CW or od <= CD:
        return
    wing_x = (ow - CW) * 0.5
    wing_y = (od - CD) * 0.5

    builder.add_box(mat_name, (0.0, +(CD + wing_y) * 0.5, z_center), (ow, wing_y, height), transform)
    builder.add_box(mat_name, (0.0, -(CD + wing_y) * 0.5, z_center), (ow, wing_y, height), transform)
    builder.add_box(mat_name, (+(CW + wing_x) * 0.5, 0.0, z_center), (wing_x, CD, height), transform)
    builder.add_box(mat_name, (-(CW + wing_x) * 0.5, 0.0, z_center), (wing_x, CD, height), transform)


def add_vertical_louver_panel(builder, mat_name, center, span_len, height, blade_depth, axis, tf, pitch=0.45):
    """
    Build a high-density vertical architectural metal brise-soleil louver screen
    (密集纵向条状金属遮阳格栅) framed with dark top & bottom carrier rails.
    axis='X' means the screen stretches along X (on +/-Y facades);
    axis='Y' means the screen stretches along Y (on +/-X facades).
    """
    cx, cy, cz = center
    count = max(3, int(round(span_len / pitch)))
    blade_thick = 0.055

    if axis == 'X':
        # Top & bottom dark steel mounting rails
        builder.add_box("MetalDarkFrame", (cx, cy, cz + height * 0.5 - 0.06), (span_len, blade_depth * 0.85, 0.12), tf)
        builder.add_box("MetalDarkFrame", (cx, cy, cz - height * 0.5 + 0.06), (span_len, blade_depth * 0.85, 0.12), tf)
        for i in range(count + 1):
            x = cx - span_len * 0.5 + span_len * (i / float(count))
            builder.add_box(mat_name, (x, cy, cz), (blade_thick, blade_depth, height - 0.18), tf)
    else:
        builder.add_box("MetalDarkFrame", (cx, cy, cz + height * 0.5 - 0.06), (blade_depth * 0.85, span_len, 0.12), tf)
        builder.add_box("MetalDarkFrame", (cx, cy, cz - height * 0.5 + 0.06), (blade_depth * 0.85, span_len, 0.12), tf)
        for i in range(count + 1):
            y = cy - span_len * 0.5 + span_len * (i / float(count))
            builder.add_box(mat_name, (cx, y, cz), (blade_depth, blade_thick, height - 0.18), tf)


def add_rooftop_hvac_cluster(builder, center_xy, roof_z, length, width, rot_90, tf):
    """
    Build a realistic office rooftop mechanical / HVAC yard:
      - Cast concrete equipment plinth (ConcreteCement)
      - Twin/triple galvanized steel chiller & AHU boxes (MetalGalvanized)
      - Dark metallic circular top exhaust fan shrouds (MetalDarkFrame)
      - Galvanized air ductwork bridging units
      - Perimeter vertical metal louver screen wall hiding the equipment!
    """
    cx, cy = center_xy
    local_tf = tf @ Matrix.Translation((cx, cy, roof_z + 0.24)) @ Matrix.Rotation(math.radians(90.0 if rot_90 else 0.0), 4, 'Z')

    # 1. Raw concrete equipment plinth pad
    builder.add_box("ConcreteCement", (0.0, 0.0, 0.16), (length, width, 0.32), local_tf)

    # 2. Chiller / AHU units seated on the plinth
    n_units = max(2, int(length // 3.4))
    unit_spacing = (length - 1.2) / float(n_units)
    for k in range(n_units):
        ux = -length * 0.5 + 0.6 + unit_spacing * (k + 0.5)
        uw = min(2.4, unit_spacing * 0.72)
        ud = max(1.8, width * 0.52)
        uh = 1.65 + (0.25 if k % 2 == 0 else 0.0)
        builder.add_box("MetalGalvanized", (ux, 0.0, 0.32 + uh * 0.5), (uw, ud, uh), local_tf)
        # Top circular dark exhaust fan cowls (2 per unit)
        for sy in (-0.24, 0.24):
            builder.add_cylinder(
                "MetalDarkFrame",
                (ux, sy * ud, 0.32 + uh),
                (ux, sy * ud, 0.32 + uh + 0.28),
                radius=min(0.45, uw * 0.28),
                segments=10,
                transform=local_tf,
            )

    # 3. Galvanized steel air duct header running along the rear of the chillers
    builder.add_box("MetalGalvanized", (0.0, +width * 0.36, 0.95), (length - 0.8, 0.55, 0.55), local_tf)
    builder.add_box("MetalDarkFrame",  (0.0, +width * 0.36, 0.55), (length - 1.2, 0.15, 0.45), local_tf)

    # 4. Vertical metal louver acoustic screen walls on front & sides of HVAC yard
    scr_h = 2.25
    add_vertical_louver_panel(
        builder, "MetalSilverLouver",
        center=(0.0, -width * 0.48, 0.32 + scr_h * 0.5),
        span_len=length - 0.2, height=scr_h, blade_depth=0.24,
        axis='X', tf=local_tf, pitch=0.28,
    )
    for sx in (-1, 1):
        add_vertical_louver_panel(
            builder, "MetalSilverLouver",
            center=(sx * (length * 0.5 - 0.10), 0.0, 0.32 + scr_h * 0.5),
            span_len=width - 0.2, height=scr_h, blade_depth=0.24,
            axis='Y', tf=local_tf, pitch=0.30,
        )
        builder.add_box("MetalDarkFrame", (sx * (length * 0.5 - 0.08), -width * 0.48, 0.32 + scr_h * 0.5), (0.14, 0.14, scr_h), local_tf)
        builder.add_box("MetalDarkFrame", (sx * (length * 0.5 - 0.08), +width * 0.48, 0.32 + scr_h * 0.5), (0.14, 0.14, scr_h), local_tf)


def add_rooftop_penthouse(builder, center_xy, roof_z, w, d, h, tf):
    """Build an architectural elevator/stairwell roof penthouse with lime walls, cement cap & metal louver vent."""
    cx, cy = center_xy
    local_tf = tf @ Matrix.Translation((cx, cy, roof_z + 0.24))
    # Concrete base plinth
    builder.add_box("ConcreteCement", (0.0, 0.0, 0.20), (w + 0.2, d + 0.2, 0.40), local_tf)
    # Matte white lime-plaster core walls
    builder.add_box("LimePlaster", (0.0, 0.0, 0.40 + h * 0.5), (w, d, h), local_tf)
    # Overhanging concrete roof slab + dark metallic coping rim
    builder.add_box("ConcreteCement", (0.0, 0.0, 0.40 + h + 0.14), (w + 0.45, d + 0.45, 0.28), local_tf)
    builder.add_box("MetalDarkFrame", (0.0, 0.0, 0.40 + h + 0.30), (w + 0.52, d + 0.52, 0.08), local_tf)
    # Dark steel service door & vertical intake louver vent on front face
    builder.add_box("MetalDarkFrame", (-w * 0.22, -(d * 0.5 + 0.04), 1.45), (1.15, 0.12, 2.15), local_tf)
    add_vertical_louver_panel(
        builder, "MetalSilverLouver",
        center=(+w * 0.18, -(d * 0.5 + 0.06), 0.40 + h * 0.56),
        span_len=w * 0.42, height=h * 0.48, blade_depth=0.18,
        axis='X', tf=local_tf, pitch=0.32,
    )


def add_courtyard_block(
    builder,
    center_xy,
    rot_deg,
    W,
    D,
    CW,
    CD,
    floors,
    ground_h=4.8,
    floor_h=4.0,
    fin_spacing=2.2,
    is_podium=False,
    accent_mat=None,
    accent_side=None,
    has_solar=False,
    has_mech_yard=False,
    sky_terrace_side=None,
    louver_screen_zones=None,
    parent_tf=None,
):
    """
    Build a high-detail PBR courtyard office block:
      - Deeply recessed windows (0.95m inset behind protruding LimePlaster floor slabs)
      - Raw ConcreteCement structural sills & soffit reveals inside every window bay
      - Dark anodized MetalDarkFrame recessed window mullions & mid-floor transoms
      - Crisp vertical brushed aluminum sun-shading fins (MetalSilverLouver)
      - Dedicated high-density vertical metal louver screen panels (brise-soleil 格栅)
      - Detailed rooftops with metallic parapet copings, HVAC yards, penthouses & walkways
    """
    cx, cy = center_xy
    local_tf = Matrix.Translation((cx, cy, 0.0)) @ Matrix.Rotation(math.radians(rot_deg), 4, 'Z')
    tf = (parent_tf @ local_tf) if parent_tf is not None else local_tf
    total_h = ground_h + (floors - 1) * floor_h

    # 1. Courtyard inner ground floor deck
    builder.add_box("PlazaPavingLight", (0.0, 0.0, 0.24), (CW + 1.0, CD + 1.0, 0.48), tf)
    builder.add_box("ConcreteCement",   (0.0, 0.0, 0.54), (CW * 0.66, CD * 0.66, 0.14), tf)
    builder.add_box("PlanterTerrace",   (0.0, 0.0, 0.58), (CW * 0.58, CD * 0.58, 0.12), tf)

    # 2. Ground Floor Deep Recessed Lobby Arcade + Structural Concrete/Lime Columns
    gf_glass_inset = 1.65
    add_hollow_ring_slab(
        builder, "CurtainGlass",
        W, D, CW + 0.7, CD + 0.7,
        z_center=ground_h * 0.5,
        height=ground_h - 0.30,
        transform=tf,
        inset=gf_glass_inset,
    )
    # Dark metallic base kick-plate & recessed arcade ceiling soffit (Cement)
    add_hollow_ring_slab(
        builder, "MetalDarkFrame",
        W, D, CW + 0.6, CD + 0.6,
        z_center=0.22,
        height=0.44,
        transform=tf,
        inset=gf_glass_inset - 0.08,
    )
    add_hollow_ring_slab(
        builder, "ConcreteCement",
        W, D, CW + 0.2, CD + 0.2,
        z_center=ground_h - 0.78,
        height=0.18,
        transform=tf,
        inset=0.25,
    )
    # Structural columns along outer perimeter on ground floor (Cement base + Lime shaft)
    col_spacing = fin_spacing * 3.0
    col_sz = 0.66
    nx_cols = max(3, int(round(W / col_spacing)))
    ny_cols = max(3, int(round(D / col_spacing)))
    for i in range(nx_cols + 1):
        x = -W * 0.5 + 0.48 + (W - 0.96) * (i / float(nx_cols))
        for sy in (-1, 1):
            y = sy * (D * 0.5 - 0.48)
            builder.add_box("ConcreteCement", (x, y, 0.55), (col_sz + 0.08, col_sz + 0.08, 1.10), tf)
            builder.add_box("LimePlaster",    (x, y, ground_h * 0.5 + 0.45), (col_sz, col_sz, ground_h - 0.90), tf)
    for j in range(1, ny_cols):
        y = -D * 0.5 + 0.48 + (D - 0.96) * (j / float(ny_cols))
        for sx in (-1, 1):
            x = sx * (W * 0.5 - 0.48)
            builder.add_box("ConcreteCement", (x, y, 0.55), (col_sz + 0.08, col_sz + 0.08, 1.10), tf)
            builder.add_box("LimePlaster",    (x, y, ground_h * 0.5 + 0.45), (col_sz, col_sz, ground_h - 0.90), tf)

    # 3. Upper Floors: Protruding LimePlaster Slabs + ConcreteCement Window Reveals/Sills + Deep Glass + Metal Fins
    spandrel_h = 0.84
    glass_inset = 0.96       # Deeply recessed windows (~0.96m reveal for authentic deep shadows!)
    mullion_inset = 0.88     # Dark metallic window frame just proud of glass
    fin_w = 0.11             # Crisp blade-thin metallic vertical louvers (格栅片)
    fin_d = 0.62             # Deep vertical projection from glass forward to slab edge!
    nx_fins = max(8, int(round((W - 1.4) / fin_spacing)))
    ny_fins = max(8, int(round((D - 1.4) / fin_spacing)))

    for f in range(floors):
        z_slab = ground_h + f * floor_h
        is_roof = (f == floors - 1)
        band_h = spandrel_h if not is_roof else 1.15

        # Outer matte chalky white LimePlaster horizontal spandrel fascia band
        add_hollow_ring_slab(
            builder, "LimePlaster",
            W, D, CW, CD,
            z_center=z_slab - band_h * 0.32,
            height=band_h,
            transform=tf,
            inset=0.0,
        )
        # Raw ConcreteCement structural window sill / underside soffit reveal ledge!
        # Clearly separates Cement (gray rough) from LimePlaster (white matte) at every floor line!
        if not is_roof:
            add_hollow_ring_slab(
                builder, "ConcreteCement",
                W, D, CW + 0.4, CD + 0.4,
                z_center=z_slab + 0.16,
                height=0.14,
                transform=tf,
                inset=0.12,
            )
            # Dark anodized metallic drip flashing trim along slab front edge
            add_hollow_ring_slab(
                builder, "MetalDarkFrame",
                W + 0.06, D + 0.06, CW + 0.4, CD + 0.4,
                z_center=z_slab + 0.24,
                height=0.06,
                transform=tf,
                inset=0.0,
            )

        # Recessed horizontal dark metallic window transom bar halfway up each floor's glass!
        if f > 0:
            z_win_mid = ground_h + (f - 1) * floor_h + floor_h * 0.68
            t_depth = 0.14
            builder.add_box("MetalDarkFrame", (0.0, +(D * 0.5 - mullion_inset), z_win_mid), (W - 2 * mullion_inset + 0.1, t_depth, 0.10), tf)
            builder.add_box("MetalDarkFrame", (0.0, -(D * 0.5 - mullion_inset), z_win_mid), (W - 2 * mullion_inset + 0.1, t_depth, 0.10), tf)
            builder.add_box("MetalDarkFrame", (+(W * 0.5 - mullion_inset), 0.0, z_win_mid), (t_depth, D - 2 * mullion_inset + 0.1, 0.10), tf)
            builder.add_box("MetalDarkFrame", (-(W * 0.5 - mullion_inset), 0.0, z_win_mid), (t_depth, D - 2 * mullion_inset + 0.1, 0.10), tf)

    upper_h = (floors - 1) * floor_h
    if upper_h > 0.5:
        z_upper_mid = ground_h + upper_h * 0.5

        # Deeply recessed mirror-smooth Low-E Curtain Glass shell
        add_hollow_ring_slab(
            builder, "CurtainGlass",
            W, D, CW + 1.2, CD + 1.2,
            z_center=z_upper_mid,
            height=upper_h - 0.18,
            transform=tf,
            inset=glass_inset,
        )

        # Inner courtyard glazing & dark metallic mullions
        c_glass_t = 0.22
        builder.add_box("AtriumGlass", (0.0, +(CD * 0.5 + 0.52), z_upper_mid), (CW + 0.9, c_glass_t, upper_h - 0.18), tf)
        builder.add_box("AtriumGlass", (0.0, -(CD * 0.5 + 0.52), z_upper_mid), (CW + 0.9, c_glass_t, upper_h - 0.18), tf)
        builder.add_box("AtriumGlass", (+(CW * 0.5 + 0.52), 0.0, z_upper_mid), (c_glass_t, CD + 0.9, upper_h - 0.18), tf)
        builder.add_box("AtriumGlass", (-(CW * 0.5 + 0.52), 0.0, z_upper_mid), (c_glass_t, CD + 0.9, upper_h - 0.18), tf)

        cnx = max(4, int(round(CW / 2.8)))
        cny = max(4, int(round(CD / 2.8)))
        for i in range(1, cnx):
            x = -CW * 0.5 + CW * (i / float(cnx))
            for sy in (-1, 1):
                builder.add_box("MetalDarkFrame", (x, sy * (CD * 0.5 + 0.34), z_upper_mid), (0.14, 0.26, upper_h), tf)
        for j in range(1, cny):
            y = -CD * 0.5 + CD * (j / float(cny))
            for sx in (-1, 1):
                builder.add_box("MetalDarkFrame", (sx * (CW * 0.5 + 0.34), y, z_upper_mid), (0.26, 0.14, upper_h), tf)

        # Primary Exterior Vertical Brushed Aluminum Louver Fins (纵向条状金属遮阳片)
        # Plus recessed dark metallic window jambs behind every fin!
        for i in range(nx_fins + 1):
            x = -W * 0.5 + 0.55 + (W - 1.10) * (i / float(nx_fins))
            for sy in (-1, 1):
                y_fin = sy * (D * 0.5 - fin_d * 0.5 - 0.10)
                y_jamb = sy * (D * 0.5 - mullion_inset)
                is_cut = (sky_terrace_side == ("+Y" if sy > 0 else "-Y") and abs(x + W * 0.06) < W * 0.18)
                if is_cut:
                    cut_z0 = ground_h + 2 * floor_h
                    cut_z1 = ground_h + 4 * floor_h
                    if cut_z0 > ground_h + 0.5:
                        builder.add_box("MetalSilverLouver", (x, y_fin, (ground_h + cut_z0) * 0.5), (fin_w, fin_d, cut_z0 - ground_h), tf)
                    if total_h > cut_z1 + 0.5:
                        builder.add_box("MetalSilverLouver", (x, y_fin, (cut_z1 + total_h) * 0.5), (fin_w, fin_d, total_h - cut_z1), tf)
                else:
                    # Every 4th vertical bay is a wider structural concrete/lime pilaster pier for architectural rhythm!
                    if i % 4 == 0 and i not in (0, nx_fins):
                        builder.add_box("ConcreteCement", (x, sy * (D * 0.5 - 0.38), z_upper_mid), (0.34, 0.72, upper_h), tf)
                        builder.add_box("MetalSilverLouver", (x, sy * (D * 0.5 - 0.04), z_upper_mid), (0.14, 0.12, upper_h), tf)
                    else:
                        builder.add_box("MetalSilverLouver", (x, y_fin, z_upper_mid), (fin_w, fin_d, upper_h), tf)
                    builder.add_box("MetalDarkFrame", (x, y_jamb, z_upper_mid), (0.12, 0.16, upper_h), tf)

        for j in range(1, ny_fins):
            y = -D * 0.5 + 0.55 + (D - 1.10) * (j / float(ny_fins))
            for sx in (-1, 1):
                x_fin = sx * (W * 0.5 - fin_d * 0.5 - 0.10)
                x_jamb = sx * (W * 0.5 - mullion_inset)
                if j % 4 == 0:
                    builder.add_box("ConcreteCement", (sx * (W * 0.5 - 0.38), y, z_upper_mid), (0.72, 0.34, upper_h), tf)
                    builder.add_box("MetalSilverLouver", (sx * (W * 0.5 - 0.04), y, z_upper_mid), (0.12, 0.14, upper_h), tf)
                else:
                    builder.add_box("MetalSilverLouver", (x_fin, y, z_upper_mid), (fin_d, fin_w, upper_h), tf)
                builder.add_box("MetalDarkFrame", (x_jamb, y, z_upper_mid), (0.16, 0.12, upper_h), tf)

        # High-Density Vertical Metal Brise-Soleil Louver Screen Zones (密排纵向金属格栅段!)
        # Mounted proudly on selected office bays (stair cores / service bays / sun-facing bays)
        if louver_screen_zones:
            for zone in louver_screen_zones:
                side, offset_frac, span_w, f_start, f_end, mat_louver = zone
                z0 = ground_h + f_start * floor_h
                z1 = ground_h + min(floors - 1, f_end) * floor_h
                if z1 <= z0 + 0.5:
                    continue
                zc = (z0 + z1) * 0.5
                zh = z1 - z0
                if side == "-Y":
                    add_vertical_louver_panel(builder, mat_louver, (offset_frac * W, -(D * 0.5 - 0.24), zc), span_w, zh, 0.38, 'X', tf, pitch=0.42)
                elif side == "+Y":
                    add_vertical_louver_panel(builder, mat_louver, (offset_frac * W, +(D * 0.5 - 0.24), zc), span_w, zh, 0.38, 'X', tf, pitch=0.42)
                elif side == "-X":
                    add_vertical_louver_panel(builder, mat_louver, (-(W * 0.5 - 0.24), offset_frac * D, zc), span_w, zh, 0.38, 'Y', tf, pitch=0.42)
                elif side == "+X":
                    add_vertical_louver_panel(builder, mat_louver, (+(W * 0.5 - 0.24), offset_frac * D, zc), span_w, zh, 0.38, 'Y', tf, pitch=0.42)

        # Corner solid LimePlaster pilasters split cleanly between floor slabs (ZERO coplanar overlap!)
        for f_seg in range(floors - 1):
            seg_z0 = ground_h + f_seg * floor_h + 0.28
            seg_z1 = ground_h + (f_seg + 1) * floor_h - spandrel_h * 0.85
            if f_seg == floors - 2:
                seg_z1 = total_h - 1.15 * 0.85
            seg_h = seg_z1 - seg_z0
            if seg_h > 0.2:
                seg_zc = (seg_z0 + seg_z1) * 0.5
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        builder.add_box(
                            "LimePlaster",
                            (sx * (W * 0.5 - 0.44), sy * (D * 0.5 - 0.44), seg_zc),
                            (0.84, 0.84, seg_h),
                            tf,
                        )

        # Deeply recessed 2-story Sky-Terrace Loggia on Building 1 (-Y plaza facade)
        if sky_terrace_side == "-Y" and floors >= 7:
            cut_z0 = ground_h + 2 * floor_h
            cut_z1 = ground_h + 4 * floor_h
            cz = (cut_z0 + cut_z1) * 0.5
            ch = cut_z1 - cut_z0
            # Recessed dark glass back wall + concrete terrace floor + glass railing
            builder.add_box("CurtainGlass",   (-W * 0.06, -(D * 0.5 - 1.55), cz), (W * 0.36, 0.25, ch - 0.2), tf)
            builder.add_box("ConcreteCement", (-W * 0.06, -(D * 0.5 - 0.85), cut_z0 + 0.14), (W * 0.36, 1.45, 0.22), tf)
            builder.add_box("CanopyGlass",    (-W * 0.06, -(D * 0.5 - 0.22), cut_z0 + 0.72), (W * 0.36, 0.08, 1.05), tf)
            builder.add_box("MetalDarkFrame", (-W * 0.06, -(D * 0.5 - 0.22), cut_z0 + 1.26), (W * 0.36, 0.14, 0.09), tf)

    # 4. Building-Specific Architectural Accents (powder-coated metal panels)
    if accent_mat and accent_side:
        if accent_side == "B1_BLUE":
            builder.add_box(accent_mat, (+W * 0.21, -(D * 0.5 - 0.16), ground_h + upper_h * 0.34), (1.7, 0.54, upper_h * 0.70), tf)
        elif accent_side == "B2_ORANGE":
            builder.add_box(accent_mat, (-W * 0.12, -(D * 0.5 - 0.42), ground_h + floor_h * 1.45), (1.8, 0.28, floor_h * 1.65), tf)
        elif accent_side == "B3_YELLOW":
            builder.add_box(accent_mat, (+(W * 0.5 - 0.16), -D * 0.18, ground_h + upper_h * 0.44), (0.54, 1.8, upper_h * 0.78), tf)
        elif accent_side == "B4_RED":
            builder.add_box(accent_mat, (-(W * 0.5 - 0.16), -D * 0.10, ground_h + upper_h * 0.52), (0.54, 1.6, upper_h * 0.85), tf)
            builder.add_box(accent_mat, (+W * 0.18, -(D * 0.5 - 0.16), ground_h + upper_h * 0.48), (1.6, 0.54, upper_h * 0.80), tf)
        elif accent_side == "B5_GREEN":
            portal_w = 10.2
            portal_h = ground_h + 1.6
            builder.add_box(accent_mat, (0.0, -(D * 0.5 - 0.18), portal_h - 0.45), (portal_w, 0.78, 0.90), tf)
            builder.add_box(accent_mat, (-portal_w * 0.5 + 0.45, -(D * 0.5 - 0.18), portal_h * 0.5), (0.90, 0.78, portal_h), tf)
            builder.add_box(accent_mat, (+portal_w * 0.5 - 0.45, -(D * 0.5 - 0.18), portal_h * 0.5), (0.90, 0.78, portal_h), tf)

    # 5. Roof Parapet Walls (LimePlaster) + Dark Metallic Flashing Coping Caps (MetalDarkFrame)
    roof_z = total_h
    parapet_h = 1.18
    parapet_t = 0.66
    coping_h = 0.12
    coping_t = parapet_t + 0.14

    # Outer LimePlaster parapet walls
    builder.add_box("LimePlaster", (0.0, +(D * 0.5 - parapet_t * 0.5), roof_z + parapet_h * 0.5), (W, parapet_t, parapet_h), tf)
    builder.add_box("LimePlaster", (0.0, -(D * 0.5 - parapet_t * 0.5), roof_z + parapet_h * 0.5), (W, parapet_t, parapet_h), tf)
    builder.add_box("LimePlaster", (+(W * 0.5 - parapet_t * 0.5), 0.0, roof_z + parapet_h * 0.5), (parapet_t, D - 2 * parapet_t, parapet_h), tf)
    builder.add_box("LimePlaster", (-(W * 0.5 - parapet_t * 0.5), 0.0, roof_z + parapet_h * 0.5), (parapet_t, D - 2 * parapet_t, parapet_h), tf)

    # Outer metallic flashing coping caps on top of parapet!
    z_cop = roof_z + parapet_h + coping_h * 0.5
    builder.add_box("MetalDarkFrame", (0.0, +(D * 0.5 - parapet_t * 0.5), z_cop), (W + 0.14, coping_t, coping_h), tf)
    builder.add_box("MetalDarkFrame", (0.0, -(D * 0.5 - parapet_t * 0.5), z_cop), (W + 0.14, coping_t, coping_h), tf)
    builder.add_box("MetalDarkFrame", (+(W * 0.5 - parapet_t * 0.5), 0.0, z_cop), (coping_t, D - 2 * parapet_t, coping_h), tf)
    builder.add_box("MetalDarkFrame", (-(W * 0.5 - parapet_t * 0.5), 0.0, z_cop), (coping_t, D - 2 * parapet_t, coping_h), tf)

    # Inner courtyard rim parapet + metallic cap
    c_par_h = 0.96
    c_par_t = 0.46
    builder.add_box("LimePlaster", (0.0, +(CD * 0.5 + c_par_t * 0.5), roof_z + c_par_h * 0.5), (CW + 2 * c_par_t, c_par_t, c_par_h), tf)
    builder.add_box("LimePlaster", (0.0, -(CD * 0.5 + c_par_t * 0.5), roof_z + c_par_h * 0.5), (CW + 2 * c_par_t, c_par_t, c_par_h), tf)
    builder.add_box("LimePlaster", (+(CW * 0.5 + c_par_t * 0.5), 0.0, roof_z + c_par_h * 0.5), (c_par_t, CD, c_par_h), tf)
    builder.add_box("LimePlaster", (-(CW * 0.5 + c_par_t * 0.5), 0.0, roof_z + c_par_h * 0.5), (c_par_t, CD, c_par_h), tf)

    z_ccop = roof_z + c_par_h + 0.05
    builder.add_box("MetalDarkFrame", (0.0, +(CD * 0.5 + c_par_t * 0.5), z_ccop), (CW + 2 * c_par_t + 0.10, c_par_t + 0.10, 0.10), tf)
    builder.add_box("MetalDarkFrame", (0.0, -(CD * 0.5 + c_par_t * 0.5), z_ccop), (CW + 2 * c_par_t + 0.10, c_par_t + 0.10, 0.10), tf)
    builder.add_box("MetalDarkFrame", (+(CW * 0.5 + c_par_t * 0.5), 0.0, z_ccop), (c_par_t + 0.10, CD, 0.10), tf)
    builder.add_box("MetalDarkFrame", (-(CW * 0.5 + c_par_t * 0.5), 0.0, z_ccop), (c_par_t + 0.10, CD, 0.10), tf)

    wing_x = (W - CW) * 0.5
    wing_y = (D - CD) * 0.5

    if is_podium:
        # ---- PODIUM STEPPED ROOFTOP TERRACE (Striped stone/cement paving + planters + pergola + glass rail) ----
        add_hollow_ring_slab(builder, "PlazaPavingLight", W - 1.2, D - 1.2, CW + 0.8, CD + 0.8, roof_z + 0.14, 0.28, tf)

        mid_w = (W + CW) * 0.5
        mid_d = (D + CD) * 0.5
        band1 = min(2.8, (W - CW) * 0.16)
        add_hollow_ring_slab(builder, "ConcreteCement",   mid_w + band1, mid_d + band1, mid_w - band1, mid_d - band1, roof_z + 0.30, 0.07, tf)
        band2 = band1 * 0.45
        add_hollow_ring_slab(builder, "PlazaPavingLight", mid_w + band2, mid_d + band2, mid_w - band2, mid_d - band2, roof_z + 0.35, 0.06, tf)

        # Perimeter raised LimePlaster planter curbs + soil fill + metallic top edge
        planter_depth = min(2.8, (W - CW) * 0.17)
        add_hollow_ring_slab(builder, "LimePlaster", W - 1.4, D - 1.4, W - 1.4 - planter_depth * 2.0, D - 1.4 - planter_depth * 2.0, roof_z + 0.40, 0.42, tf)
        add_hollow_ring_slab(builder, "PlanterTerrace", W - 1.9, D - 1.9, W - 0.9 - planter_depth * 2.0, D - 0.9 - planter_depth * 2.0, roof_z + 0.48, 0.34, tf)

        # Courtyard glass balustrade + stainless steel posts & top rail
        rail_z = roof_z + c_par_h + 0.50
        builder.add_box("CanopyGlass",    (0.0, +(CD * 0.5 + 0.22), rail_z), (CW + 0.5, 0.06, 0.90), tf)
        builder.add_box("CanopyGlass",    (0.0, -(CD * 0.5 + 0.22), rail_z), (CW + 0.5, 0.06, 0.90), tf)
        builder.add_box("CanopyGlass",    (+(CW * 0.5 + 0.22), 0.0, rail_z), (0.06, CD + 0.5, 0.90), tf)
        builder.add_box("CanopyGlass",    (-(CW * 0.5 + 0.22), 0.0, rail_z), (0.06, CD + 0.5, 0.90), tf)
        builder.add_box("MetalSilverLouver", (0.0, +(CD * 0.5 + 0.22), rail_z + 0.47), (CW + 0.6, 0.10, 0.06), tf)
        builder.add_box("MetalSilverLouver", (0.0, -(CD * 0.5 + 0.22), rail_z + 0.47), (CW + 0.6, 0.10, 0.06), tf)
        builder.add_box("MetalSilverLouver", (+(CW * 0.5 + 0.22), 0.0, rail_z + 0.47), (0.10, CD + 0.6, 0.06), tf)
        builder.add_box("MetalSilverLouver", (-(CW * 0.5 + 0.22), 0.0, rail_z + 0.47), (0.10, CD + 0.6, 0.06), tf)

        # Sleek rooftop terrace metal-and-wood pergola trellis on one wing (if space allows)
        if wing_x >= 8.5 and D >= 26.0:
            perg_x = +(CW * 0.5 + wing_x * 0.5)
            perg_len = min(10.0, CD * 0.72)
            perg_w = min(4.0, wing_x * 0.45)
            for sy in (-0.45, 0.45):
                for sx in (-0.45, 0.45):
                    builder.add_box("MetalDarkFrame", (perg_x + sx * perg_w, sy * perg_len, roof_z + 1.65), (0.16, 0.16, 2.8), tf)
            builder.add_box("MetalDarkFrame", (perg_x, 0.0, roof_z + 3.05), (perg_w + 0.3, perg_len + 0.3, 0.14), tf)
            for k in range(9):
                ly = -perg_len * 0.46 + perg_len * 0.92 * (k / 8.0)
                builder.add_box("WoodPavilion", (perg_x, ly, roof_z + 3.08), (perg_w - 0.15, 0.14, 0.18), tf)
    else:
        # ---- TOWER ROOFTOP ARCHITECTURE (Precast cement deck, walkways, penthouses, HVAC, steel framing) ----
        add_hollow_ring_slab(builder, "RoofDeckConcrete", W - 1.2, D - 1.2, CW + 0.8, CD + 0.8, roof_z + 0.12, 0.24, tf)

        # Crisp raised roof expansion-joint grid ribs
        grid_step = 4.0
        gx = int((W - 2.4) / grid_step)
        gy = int((D - 2.4) / grid_step)
        hw, hd = W * 0.5 - 1.2, D * 0.5 - 1.2
        hcw, hcd = CW * 0.5 + 0.7, CD * 0.5 + 0.7

        for i in range(1, gx):
            x = -hw + (2 * hw) * (i / float(gx))
            if abs(x) <= hcw:
                seg_len = hd - hcd
                if seg_len > 0.5:
                    builder.add_box("RoofGridSeam", (x, +(hcd + seg_len * 0.5), roof_z + 0.26), (0.20, seg_len, 0.07), tf)
                    builder.add_box("RoofGridSeam", (x, -(hcd + seg_len * 0.5), roof_z + 0.26), (0.20, seg_len, 0.07), tf)
            else:
                builder.add_box("RoofGridSeam", (x, 0.0, roof_z + 0.26), (0.20, 2 * hd, 0.07), tf)

        for j in range(1, gy):
            y = -hd + (2 * hd) * (j / float(gy))
            if abs(y) <= hcd:
                seg_len = hw - hcw
                if seg_len > 0.5:
                    builder.add_box("RoofGridSeam", (+(hcw + seg_len * 0.5), y, roof_z + 0.26), (seg_len, 0.20, 0.07), tf)
                    builder.add_box("RoofGridSeam", (-(hcw + seg_len * 0.5), y, roof_z + 0.26), (seg_len, 0.20, 0.07), tf)
            else:
                builder.add_box("RoofGridSeam", (0.0, y, roof_z + 0.26), (2 * hw, 0.20, 0.07), tf)

        # Raised concrete maintenance walkway loop around the courtyard perimeter
        add_hollow_ring_slab(builder, "ConcreteCement", CW + 4.4, CD + 4.4, CW + 1.6, CD + 1.6, roof_z + 0.28, 0.10, tf)

        # Atrium architectural steel trellis beams spanning across courtyard edges (subtle overhead detail!)
        for k in range(3):
            bx = -CW * 0.25 + CW * 0.25 * k
            builder.add_box("MetalDarkFrame", (bx, 0.0, roof_z + c_par_h + 0.04), (0.18, CD + 0.8, 0.22), tf)
        # Perimeter rooftop safety handrail (silver metal) around courtyard rim
        builder.add_box("MetalSilverLouver", (0.0, +(CD * 0.5 + 0.24), roof_z + c_par_h + 0.45), (CW + 0.6, 0.06, 0.06), tf)
        builder.add_box("MetalSilverLouver", (0.0, -(CD * 0.5 + 0.24), roof_z + c_par_h + 0.45), (CW + 0.6, 0.06, 0.06), tf)
        builder.add_box("MetalSilverLouver", (+(CW * 0.5 + 0.24), 0.0, roof_z + c_par_h + 0.45), (0.06, CD + 0.6, 0.06), tf)
        builder.add_box("MetalSilverLouver", (-(CW * 0.5 + 0.24), 0.0, roof_z + c_par_h + 0.45), (0.06, CD + 0.6, 0.06), tf)

        # Rooftop Elevator/Stairwell Penthouse + Louvered HVAC Chiller Yard!
        if wing_x > 7.5:
            add_rooftop_penthouse(
                builder,
                center_xy=(-(CW * 0.5 + wing_x * 0.52), +CD * 0.26),
                roof_z=roof_z,
                w=min(5.2, wing_x * 0.50),
                d=6.8,
                h=2.9,
                tf=tf,
            )
            add_rooftop_hvac_cluster(
                builder,
                center_xy=(+(CW * 0.5 + wing_x * 0.52), -CD * 0.08),
                roof_z=roof_z,
                length=min(12.5, CD * 0.72),
                width=min(4.8, wing_x * 0.48),
                rot_90=True,
                tf=tf,
            )

        # Tilted Solar Photovoltaic Panel Array on Steel Racks (Building 2 NW roof)
        if has_solar:
            for row in range(3):
                y_pos = +(CD * 0.5 + 2.0 + row * 2.2)
                if y_pos < D * 0.5 - 1.8:
                    span = W * 0.70
                    builder.add_rotated_box("RoofSolarPanel", (0.0, y_pos, roof_z + 0.85), (span, 1.65, 0.08), (18.0, 0.0, 0.0), tf)
                    builder.add_rotated_box("MetalSilverLouver", (0.0, y_pos, roof_z + 0.80), (span + 0.06, 1.70, 0.05), (18.0, 0.0, 0.0), tf)
                    for s_i in range(5):
                        sx = -span * 0.44 + span * 0.88 * (s_i / 4.0)
                        builder.add_box("MetalGalvanized", (sx, y_pos + 0.45, roof_z + 0.55), (0.12, 0.12, 0.62), tf)
                        builder.add_box("MetalGalvanized", (sx, y_pos - 0.45, roof_z + 0.40), (0.12, 0.12, 0.34), tf)

        # Extra wide open mechanical chiller yard on Building 5's north roof wing (matches photo!)
        if has_mech_yard and wing_y > 7.0:
            add_rooftop_hvac_cluster(
                builder,
                center_xy=(0.0, +(CD * 0.5 + wing_y * 0.52)),
                roof_z=roof_z,
                length=min(19.0, CW * 0.92),
                width=min(5.4, wing_y * 0.52),
                rot_90=False,
                tf=tf,
            )

    return total_h


# =============================================================================
# GLASS ENTRANCE CANOPY & GARDEN PAVILION
# =============================================================================

def add_glass_canopy(builder, center_xy, rot_deg, length, width, height=4.4, bays=6):
    cx, cy = center_xy
    tf = Matrix.Translation((cx, cy, 0.0)) @ Matrix.Rotation(math.radians(rot_deg), 4, 'Z')

    builder.add_box("CanopyGlass",    (0.0, 0.0, height), (length, width, 0.12), tf)
    builder.add_box("MetalDarkFrame", (0.0, +width * 0.5, height - 0.05), (length + 0.24, 0.24, 0.34), tf)
    builder.add_box("MetalDarkFrame", (0.0, -width * 0.5, height - 0.05), (length + 0.24, 0.24, 0.34), tf)
    builder.add_box("MetalDarkFrame", (+length * 0.5, 0.0, height - 0.05), (0.24, width, 0.34), tf)
    builder.add_box("MetalDarkFrame", (-length * 0.5, 0.0, height - 0.05), (0.24, width, 0.34), tf)

    for i in range(bays + 1):
        x = -length * 0.5 + length * (i / float(bays))
        builder.add_box("MetalSilverLouver", (x, 0.0, height - 0.16), (0.14, width - 0.1, 0.22), tf)
        if i % 2 == 0 or i == bays:
            for sy in (-1, 1):
                builder.add_cylinder(
                    "MetalDarkFrame",
                    (x, sy * (width * 0.42), 0.0),
                    (x, sy * (width * 0.42), height - 0.18),
                    radius=0.14,
                    segments=10,
                    transform=tf,
                )


def add_plaza_pavilion(builder, center_xy, rot_deg):
    cx, cy = center_xy
    tf = Matrix.Translation((cx, cy, 0.25)) @ Matrix.Rotation(math.radians(rot_deg), 4, 'Z')
    builder.add_box("ConcreteCement", (0.0, 0.0, 0.18), (9.0, 6.0, 0.36), tf)
    for sx in (-1, 1):
        for sy in (-1, 1):
            builder.add_box("MetalDarkFrame", (sx * 3.8, sy * 2.4, 2.0), (0.26, 0.26, 3.6), tf)
    builder.add_box("WoodPavilion",   (0.0, 0.0, 3.95), (9.6, 6.6, 0.28), tf)
    builder.add_box("MetalDarkFrame", (0.0, 0.0, 4.18), (9.8, 6.8, 0.16), tf)


# =============================================================================
# ELEVATED SKYBRIDGE NETWORK
# =============================================================================

def add_skybridge_segment(builder, pts_3d, width=5.2, pier_indices=None, add_railings=True, deck_z_offset=0.0):
    hw = width * 0.5
    pts_off = [(p[0], p[1], p[2] + deck_z_offset) for p in pts_3d]

    builder.add_ribbon("PlazaPavingLight", pts_off, hw, z0=-0.16, z1=0.08, closed=False)
    builder.add_ribbon("ConcreteCement",   pts_off, hw * 0.78, z0=-0.78, z1=-0.16, closed=False)

    if add_railings:
        n = len(pts_off)
        left_line, right_line = [], []
        for i in range(n):
            p = Vector(pts_off[i])
            if i == 0:
                t = Vector(pts_off[1]) - p
            elif i == n - 1:
                t = p - Vector(pts_off[-2])
            else:
                t = Vector(pts_off[i + 1]) - Vector(pts_off[i - 1])
            t.z = 0.0
            if t.length < 1e-6:
                t = Vector((1, 0, 0))
            t.normalize()
            nrm = Vector((-t.y, t.x, 0.0))
            lp = p + nrm * (hw - 0.15)
            rp = p - nrm * (hw - 0.15)
            left_line.append((lp.x, lp.y, lp.z))
            right_line.append((rp.x, rp.y, rp.z))

        for side_line in (left_line, right_line):
            builder.add_ribbon("LimePlaster",       side_line, 0.15, z0=0.06, z1=0.46, closed=False)
            builder.add_ribbon("CanopyGlass",       side_line, 0.05, z0=0.46, z1=1.14, closed=False)
            builder.add_ribbon("MetalSilverLouver", side_line, 0.08, z0=1.14, z1=1.24, closed=False)

    if pier_indices:
        for idx in pier_indices:
            if 0 <= idx < len(pts_off):
                px, py, pz = pts_off[idx]
                if pz > 1.5:
                    builder.add_cylinder("ConcreteCement", (px, py, 0.0), (px, py, pz - 0.65), radius=0.48, segments=12)
                    builder.add_box("MetalDarkFrame", (px, py, pz - 0.60), (1.38, 1.38, 0.42))


def build_skybridges(builder):
    z_deck = 8.4

    spine_pts = [
        (16.0,  78.0, z_deck),
        (14.0,  62.0, z_deck),
        (12.0,  46.0, z_deck),
        (10.0,  30.0, z_deck),
        ( 8.0,  14.0, z_deck),
        ( 6.0,   1.0, z_deck),
        ( 4.8,  -7.5, 4.6),
        ( 3.6, -15.5, 0.40),
    ]
    add_skybridge_segment(builder, spine_pts, width=5.6, pier_indices=[1, 2, 3, 4, 5])

    b4_branch = [
        (14.8, 47.0, z_deck),
        (24.5, 46.0, z_deck),
        (34.0, 45.0, z_deck),
    ]
    add_skybridge_segment(builder, b4_branch, width=4.6, pier_indices=[1], deck_z_offset=-0.03)

    b5_branch = [
        (11.8, 22.0, z_deck),
        (22.5, 16.5, z_deck),
        (33.5, 11.0, z_deck),
        (43.5,  6.2, z_deck),
    ]
    add_skybridge_segment(builder, b5_branch, width=4.8, pier_indices=[1, 2], deck_z_offset=-0.03)

    b5_tf = Matrix.Translation((90.0, -14.0, 0.0)) @ Matrix.Rotation(math.radians(-18.0), 4, 'Z')
    g_pts = []
    for lx in (-56.0, -44.0, -32.0, -20.0):
        wp = b5_tf @ Vector((lx, -19.8, z_deck))
        g_pts.append((wp.x, wp.y, wp.z))
    add_skybridge_segment(builder, g_pts, width=3.6, pier_indices=[1, 2], deck_z_offset=-0.05)

    west_conn = [
        (-54.0, 52.0, 5.0),
        (-45.0, 62.0, 5.0),
        (-34.0, 71.0, 5.0),
    ]
    add_skybridge_segment(builder, west_conn, width=4.4, pier_indices=[1])


# =============================================================================
# CENTRAL PLAZA, CURVED STRIPED WALKWAYS, MOUNDS & PERIMETER ROADS
# =============================================================================

def build_site_and_plaza(builder):
    builder.add_box("AsphaltRoad", (6.0, 5.0, -0.60), (305.0, 285.0, 1.20))

    builder.add_box("SidewalkCurb", (-130.0,   5.0, 0.14), (24.0, 285.0, 0.28))
    builder.add_box("TerrainLawn",  (-134.0,   5.0, 0.28), (14.0, 280.0, 0.12))
    builder.add_box("SidewalkCurb", (  16.0, -131.0, 0.14), (285.0, 14.0, 0.28))
    builder.add_box("TerrainLawn",  (  16.0, -133.5, 0.28), (280.0,  7.0, 0.12))

    campus_outer = sample_catmull_rom([
        (-86.0, -82.0), ( 42.0, -84.0), ( 96.0, -68.0), (124.0, -18.0),
        (114.0,  62.0), ( 76.0, 114.0), (-46.0, 122.0), (-96.0,  76.0), (-96.0, -18.0),
    ], samples_per_seg=6, closed=True)
    builder.add_extruded_polygon("SidewalkCurb", campus_outer, 0.0, 0.18)

    campus_inner = sample_catmull_rom([
        (-83.0, -79.0), ( 40.0, -81.0), ( 92.0, -65.0), (120.0, -17.0),
        (110.0,  59.0), ( 73.0, 110.0), (-44.0, 118.0), (-92.0,  73.0), (-92.0, -17.0),
    ], samples_per_seg=6, closed=True)
    builder.add_extruded_polygon("PlazaPavingLight", campus_inner, 0.16, 0.24)

    ribbon_a = sample_catmull_rom([
        (-28.0, -34.0), (-10.0, -24.0), ( 6.0, -42.0), (26.0, -58.0), (56.0, -54.0), (78.0, -34.0),
    ], samples_per_seg=10, closed=False)
    builder.add_ribbon("PlazaPavingBand",  ribbon_a, half_width=5.0, z0=0.23, z1=0.275)
    builder.add_ribbon("PlazaPavingLight", ribbon_a, half_width=3.2, z0=0.25, z1=0.295)
    builder.add_ribbon("PlazaPavingBand",  ribbon_a, half_width=1.4, z0=0.27, z1=0.315)

    ribbon_b = sample_catmull_rom([
        (-54.0,  10.0), (-28.0,  14.0), (-2.0,  -4.0), (16.0,   4.0), (40.0,  -4.0), (64.0, -24.0),
    ], samples_per_seg=10, closed=False)
    builder.add_ribbon("PlazaPavingBand",  ribbon_b, half_width=4.4, z0=0.23, z1=0.272)
    builder.add_ribbon("PlazaPavingLight", ribbon_b, half_width=2.6, z0=0.25, z1=0.292)
    builder.add_ribbon("PlazaPavingBand",  ribbon_b, half_width=1.1, z0=0.27, z1=0.312)

    ribbon_c = sample_catmull_rom([
        (-36.0,  32.0), (-18.0,  46.0), ( 4.0,  42.0), (14.0,  22.0), (-4.0,   6.0), (-26.0,  14.0),
    ], samples_per_seg=8, closed=True)
    builder.add_ribbon("PlazaPavingBand",  ribbon_c, half_width=3.2, z0=0.23, z1=0.270)
    builder.add_ribbon("PlazaPavingLight", ribbon_c, half_width=1.6, z0=0.25, z1=0.290)

    jogging_loop = sample_catmull_rom([
        (-22.0, -34.0), ( 2.0, -56.0), (34.0, -64.0), (60.0, -48.0), (58.0, -20.0),
        ( 34.0,  10.0), (22.0,  44.0), (-4.0,  58.0), (-34.0, 48.0), (-42.0, 20.0), (-30.0, -8.0),
    ], samples_per_seg=10, closed=True)
    builder.add_ribbon("JoggingTrackRed", jogging_loop, half_width=1.15, z0=0.28, z1=0.34, closed=True)

    # Mound 1: Main Central-South Oval Park Island
    mound_main_pts = sample_catmull_rom([
        ( 4.0, -30.0), (20.0, -48.0), (44.0, -46.0), (54.0, -26.0),
        (42.0,  -6.0), (20.0,   2.0), ( 2.0, -12.0),
    ], samples_per_seg=8, closed=True)
    builder.add_ribbon("LimePlaster", mound_main_pts, half_width=0.45, z0=0.22, z1=0.52, closed=True)
    builder.add_mound("TerrainLawn", mound_main_pts, base_z=0.32, peak_height=2.25, center_override=(27.0, -24.0), rings=5)

    mound_path = sample_catmull_rom([
        ( 7.0, -34.0), (16.0, -28.0), (25.0, -20.0), (34.0, -13.0), (42.0, -8.0),
    ], samples_per_seg=6, closed=False)
    mound_path_3d = []
    for x, y in mound_path:
        dist = math.hypot((x - 27.0) / 26.0, (y + 24.0) / 23.0)
        t = max(0.0, min(1.0, 1.0 - dist))
        z_surf = 0.32 + 2.25 * math.sin(t * math.pi * 0.5)
        mound_path_3d.append((x, y, z_surf + 0.08))
    builder.add_ribbon("PlazaPavingLight", mound_path_3d, half_width=0.95, z0=-0.12, z1=0.06)

    # Sunken Underground Access Portal (Raw Cement retaining walls + dark steel frame)
    portal_tf = Matrix.Translation((44.0, -34.0, 0.0)) @ Matrix.Rotation(math.radians(-30.0), 4, 'Z')
    builder.add_box("ConcreteCement", ( 0.0,  3.2, 0.90), (9.5, 0.65, 1.8), portal_tf)
    builder.add_box("ConcreteCement", ( 0.0, -3.2, 0.90), (9.5, 0.65, 1.8), portal_tf)
    builder.add_box("ConcreteCement", (-4.4,  0.0, 1.25), (0.8, 7.0, 2.5), portal_tf)
    builder.add_box("SunkenVoid",     (-1.4,  0.0, 0.30), (5.4, 5.6, 0.50), portal_tf)
    builder.add_box("MetalDarkFrame", (-3.8,  0.0, 0.95), (0.3, 5.4, 1.70), portal_tf)

    # Mound 2: North-West Park Island
    mound_nw_pts = sample_catmull_rom([
        (-34.0, 22.0), (-16.0, 18.0), (-4.0, 28.0), (-8.0, 44.0), (-26.0, 46.0), (-38.0, 36.0),
    ], samples_per_seg=6, closed=True)
    builder.add_ribbon("LimePlaster", mound_nw_pts, half_width=0.40, z0=0.22, z1=0.48, closed=True)
    builder.add_mound("TerrainLawn", mound_nw_pts, base_z=0.30, peak_height=1.55, rings=4)

    # Mound 3: West Pocket Island
    mound_w_pts = sample_catmull_rom([
        (-24.0, -14.0), (-10.0, -18.0), (-6.0, -4.0), (-18.0, 4.0),
    ], samples_per_seg=5, closed=True)
    builder.add_ribbon("LimePlaster", mound_w_pts, half_width=0.35, z0=0.22, z1=0.44, closed=True)
    builder.add_mound("TerrainLawn", mound_w_pts, base_z=0.28, peak_height=1.15, rings=4)

    # Mound 4: North-East Lawn Pocket
    mound_ne_pts = sample_catmull_rom([
        (20.0, 24.0), (36.0, 22.0), (42.0, 32.0), (32.0, 40.0), (18.0, 36.0),
    ], samples_per_seg=5, closed=True)
    builder.add_ribbon("LimePlaster", mound_ne_pts, half_width=0.35, z0=0.22, z1=0.44, closed=True)
    builder.add_mound("TerrainLawn", mound_ne_pts, base_z=0.28, peak_height=1.1, rings=4)

    add_plaza_pavilion(builder, center_xy=(-15.5, -42.0), rot_deg=12.0)

    # Road Markings & Traffic Median
    for y in range(-95, 118, 10):
        builder.add_box("RoadMarking", (-108.0, float(y), 0.03), (0.30, 4.6, 0.04))
    for x in range(-80, 112, 10):
        builder.add_box("RoadMarking", (float(x), -98.0, 0.03), (4.6, 0.30, 0.04))
    builder.add_box("SidewalkCurb", (12.0, -107.0, 0.14), (210.0, 4.4, 0.28))
    builder.add_box("TerrainLawn",  (12.0, -107.0, 0.27), (206.0, 3.2, 0.12))
    for x in range(-80, 118, 10):
        builder.add_box("RoadMarking", (float(x), -116.5, 0.03), (4.6, 0.30, 0.04))

    for cx_walk in (-22.0, 28.0, 68.0):
        for k in range(7):
            builder.add_box("RoadMarking", (cx_walk + k * 0.9, -91.5, 0.035), (0.45, 4.2, 0.04))

    median_pts = sample_catmull_rom([
        (46.0, -86.0), (60.0, -89.0), (56.0, -76.0),
    ], samples_per_seg=4, closed=True)
    builder.add_extruded_polygon("SidewalkCurb", median_pts, 0.0, 0.24)
    builder.add_mound("TerrainLawn", median_pts, base_z=0.22, peak_height=0.55, rings=3)

    # SW Parking Lot
    builder.add_box("AsphaltRoad", (-72.0, -70.0, 0.23), (24.0, 28.0, 0.06))
    for i in range(6):
        py = -81.0 + i * 3.6
        builder.add_box("RoadMarking", (-77.5, py, 0.27), (5.5, 0.16, 0.03))
        if i < 3:
            builder.add_box("ParkingBlue", (-77.5, py + 1.8, 0.265), (4.8, 2.8, 0.025))
    for i in range(5):
        py = -79.0 + i * 3.6
        builder.add_box("RoadMarking", (-66.0, py, 0.27), (5.2, 0.16, 0.03))

    # Two Glass Canopies
    add_glass_canopy(builder, center_xy=(-61.5, -66.0), rot_deg=90.0, length=24.0, width=6.4, height=4.4, bays=6)
    add_glass_canopy(builder, center_xy=( 82.0, -76.0), rot_deg=18.0, length=20.0, width=7.2, height=4.8, bays=5)


# =============================================================================
# 5 CAMPUS BUILDINGS WITH VERTICAL METAL LOUVER SCREENS & DETAILED ROOFTOPS
# =============================================================================

def build_building_1(builder):
    """Building 1 (SW Foreground): 8F Main Tower + 3F Podium with champagne/silver vertical louver screens."""
    add_courtyard_block(
        builder,
        center_xy=(-50.0, -26.0),
        rot_deg=0.0,
        W=44.0, D=42.0,
        CW=18.0, CD=15.0,
        floors=8,
        ground_h=4.8, floor_h=4.0,
        fin_spacing=2.15,
        is_podium=False,
        accent_mat="AccentBlue",
        accent_side="B1_BLUE",
        sky_terrace_side="-Y",
        # High-density vertical metal brise-soleil louver zones (纵向条状金属格栅)
        louver_screen_zones=[
            ("-X", -0.26, 6.4, 0, 7, "MetalChampagne"),
            ("-X", +0.26, 4.8, 3, 7, "MetalSilverLouver"),
            ("-Y", -0.32, 5.4, 0, 7, "MetalChampagne"),
            ("+X", +0.22, 6.0, 1, 7, "MetalSilverLouver"),
        ],
    )
    add_courtyard_block(
        builder,
        center_xy=(-38.0, -64.0),
        rot_deg=0.0,
        W=38.0, D=36.0,
        CW=15.5, CD=14.5,
        floors=3,
        ground_h=4.6, floor_h=4.0,
        fin_spacing=2.15,
        is_podium=True,
        louver_screen_zones=[
            ("-Y", +0.24, 5.5, 0, 2, "MetalChampagne"),
            ("+X", -0.22, 5.0, 0, 2, "MetalSilverLouver"),
        ],
    )


def build_building_2(builder):
    """Building 2 (West / Mid-Left): Standalone 7F Courtyard Block with Solar PV & Vertical Louvers."""
    add_courtyard_block(
        builder,
        center_xy=(-72.0, 34.0),
        rot_deg=-18.0,
        W=38.0, D=34.0,
        CW=16.0, CD=12.0,
        floors=7,
        ground_h=4.6, floor_h=4.0,
        fin_spacing=2.15,
        is_podium=False,
        accent_mat="AccentOrange",
        accent_side="B2_ORANGE",
        has_solar=True,
        louver_screen_zones=[
            ("-Y", +0.25, 5.2, 0, 6, "MetalChampagne"),
            ("-X",  0.00, 5.5, 1, 6, "MetalSilverLouver"),
        ],
    )


def build_building_3(builder):
    """Building 3 (NW / Top-Left): 8F Main Tower + 3F Podium."""
    add_courtyard_block(
        builder,
        center_xy=(-24.0, 92.0),
        rot_deg=0.0,
        W=42.0, D=40.0,
        CW=17.0, CD=14.5,
        floors=8,
        ground_h=4.8, floor_h=4.0,
        fin_spacing=2.2,
        is_podium=False,
        accent_mat="AccentYellow",
        accent_side="B3_YELLOW",
        louver_screen_zones=[
            ("-Y", -0.24, 5.8, 0, 7, "MetalSilverLouver"),
            ("-X", +0.20, 5.4, 2, 7, "MetalChampagne"),
        ],
    )
    add_courtyard_block(
        builder,
        center_xy=(-12.0, 58.0),
        rot_deg=0.0,
        W=34.0, D=30.0,
        CW=13.5, CD=11.5,
        floors=3,
        ground_h=4.6, floor_h=4.0,
        fin_spacing=2.2,
        is_podium=True,
    )


def build_building_4(builder):
    """Building 4 (NE / Top-Center-Right): 8F Main Tower + 3F Podium."""
    add_courtyard_block(
        builder,
        center_xy=(56.0, 80.0),
        rot_deg=0.0,
        W=42.0, D=40.0,
        CW=16.5, CD=14.5,
        floors=8,
        ground_h=4.8, floor_h=4.0,
        fin_spacing=2.2,
        is_podium=False,
        accent_mat="AccentRed",
        accent_side="B4_RED",
        louver_screen_zones=[
            ("-X", +0.24, 5.6, 0, 7, "MetalSilverLouver"),
            ("-Y", -0.22, 5.2, 1, 7, "MetalChampagne"),
        ],
    )
    add_courtyard_block(
        builder,
        center_xy=(52.0, 45.0),
        rot_deg=0.0,
        W=38.0, D=32.0,
        CW=14.5, CD=12.0,
        floors=3,
        ground_h=4.6, floor_h=4.0,
        fin_spacing=2.2,
        is_podium=True,
    )


def build_building_5(builder):
    """Building 5 (East / Far Right): 6F Wide Courtyard Block + 3F Fused Wing."""
    b5_tf = Matrix.Translation((90.0, -14.0, 0.0)) @ Matrix.Rotation(math.radians(-18.0), 4, 'Z')

    add_courtyard_block(
        builder,
        center_xy=(0.0, 0.0),
        rot_deg=0.0,
        W=46.0, D=40.0,
        CW=20.0, CD=16.0,
        floors=6,
        ground_h=4.8, floor_h=4.0,
        fin_spacing=2.2,
        is_podium=False,
        accent_mat="AccentGreen",
        accent_side="B5_GREEN",
        has_mech_yard=True,
        louver_screen_zones=[
            ("-Y", -0.28, 6.2, 0, 5, "MetalChampagne"),
            ("+X", +0.18, 6.0, 0, 5, "MetalSilverLouver"),
        ],
        parent_tf=b5_tf,
    )
    add_courtyard_block(
        builder,
        center_xy=(-41.0, -6.0),
        rot_deg=0.0,
        W=38.0, D=24.0,
        CW=16.0, CD=9.5,
        floors=3,
        ground_h=4.6, floor_h=4.0,
        fin_spacing=2.2,
        is_podium=True,
        louver_screen_zones=[
            ("-Y", +0.20, 5.2, 0, 2, "MetalSilverLouver"),
        ],
        parent_tf=b5_tf,
    )


# =============================================================================
# CAMERAS, LIGHTING & PREVIEW RENDERING
# =============================================================================

def point_camera_at(cam_obj, target_pt):
    direction = Vector(target_pt) - cam_obj.location
    rot_quat = direction.to_track_quat('-Z', 'Y')
    cam_obj.rotation_euler = rot_quat.to_euler()


def setup_lighting_and_cameras(scene):
    world = bpy.data.worlds.new("CampusDaylight")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    try:
        sky.sky_type = 'NISHITA'
        sky.sun_disc = False
        sky.sun_elevation = math.radians(48.0)
        sky.sun_rotation = math.radians(35.0)
        sky.air_density = 1.2
        sky.dust_density = 1.0
        bg.inputs["Strength"].default_value = 0.45
    except Exception:
        bg.inputs["Color"].default_value = (0.55, 0.70, 0.90, 1.0)
        bg.inputs["Strength"].default_value = 0.75
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Warm crisp afternoon sunlight so recessed windows, vertical louvers, and metallic highlights pop!
    sun_data = bpy.data.lights.new("SunKey", type='SUN')
    sun_data.energy = 4.2
    sun_data.angle = math.radians(0.8)
    sun_data.color = (1.0, 0.96, 0.90)
    sun_obj = bpy.data.objects.new("SunKey", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = Euler((math.radians(42.0), math.radians(-20.0), math.radians(-38.0)), 'XYZ')

    # Camera 1: Reference Aerial Angle (SW -> NE)
    cam1_data = bpy.data.cameras.new("CamAerialRef")
    cam1_data.lens = 30.0
    cam1_data.clip_start = 1.0
    cam1_data.clip_end = 1500.0
    cam1 = bpy.data.objects.new("CamAerialRef", cam1_data)
    scene.collection.objects.link(cam1)
    cam1.location = Vector((-124.0, -162.0, 126.0))
    point_camera_at(cam1, (8.0, 12.0, 8.0))

    # Camera 2: Alternate Overview Angle (SE -> NW)
    cam2_data = bpy.data.cameras.new("CamOverviewAlt")
    cam2_data.lens = 30.0
    cam2_data.clip_start = 1.0
    cam2_data.clip_end = 1500.0
    cam2 = bpy.data.objects.new("CamOverviewAlt", cam2_data)
    scene.collection.objects.link(cam2)
    cam2.location = Vector((172.0, -138.0, 132.0))
    point_camera_at(cam2, (-4.0, 14.0, 10.0))

    # Camera 3: Architectural Close-Up (Building 1 Facade Recesses, Metal Louvers, Rooftop HVAC & PBR Materials!)
    cam3_data = bpy.data.cameras.new("CamCloseupPBR")
    cam3_data.lens = 42.0
    cam3_data.clip_start = 0.5
    cam3_data.clip_end = 1000.0
    cam3 = bpy.data.objects.new("CamCloseupPBR", cam3_data)
    scene.collection.objects.link(cam3)
    cam3.location = Vector((-104.0, -86.0, 44.0))
    point_camera_at(cam3, (-48.0, -30.0, 22.0))

    scene.camera = cam1
    return cam1, cam2, cam3


def render_low_quality_previews(scene, cam1, cam2, cam3):
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 5
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 660
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'

    try:
        scene.view_settings.view_transform = 'AgX'
        scene.view_settings.look = 'AgX - Punchy'
    except Exception:
        scene.view_settings.view_transform = 'Filmic'
    scene.view_settings.exposure = -0.65

    for cam, out_path in ((cam1, PREVIEW_MAIN), (cam2, PREVIEW_ALT), (cam3, PREVIEW_CLOSEUP)):
        scene.camera = cam
        scene.render.filepath = out_path
        bpy.ops.render.render(write_still=True)


# =============================================================================
# GLTF EXPORT & SCENE STATS
# =============================================================================

def count_mesh_stats():
    total_verts = 0
    total_tris = 0
    mesh_objs = 0
    for obj in bpy.data.objects:
        if obj.type == 'MESH':
            mesh_objs += 1
            m = obj.data
            total_verts += len(m.vertices)
            m.calc_loop_triangles()
            total_tris += len(m.loop_triangles)
    return mesh_objs, total_verts, total_tris


def export_campus_glbs(collections_map):
    bpy.ops.object.select_all(action='DESELECT')
    for obj in bpy.data.objects:
        if obj.type == 'MESH':
            obj.select_set(True)

    bpy.ops.export_scene.gltf(
        filepath=GLB_MASTER,
        export_format='GLB',
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials='EXPORT',
        export_cameras=False,
        export_lights=False,
    )

    for part_name, col in collections_map.items():
        bpy.ops.object.select_all(action='DESELECT')
        for obj in col.objects:
            if obj.type == 'MESH':
                obj.select_set(True)
        part_path = os.path.join(PARTS_DIR, f"{part_name}.glb")
        bpy.ops.export_scene.gltf(
            filepath=part_path,
            export_format='GLB',
            use_selection=True,
            export_yup=True,
            export_apply=True,
            export_texcoords=True,
            export_normals=True,
            export_materials='EXPORT',
            export_cameras=False,
            export_lights=False,
        )


# =============================================================================
# MAIN ENTRYPOINT
# =============================================================================

def main():
    clear_scene()
    scene = bpy.context.scene
    mats = create_materials()

    col_names = [
        ("building_1_sw", build_building_1),
        ("building_2_w",  build_building_2),
        ("building_3_nw", build_building_3),
        ("building_4_ne", build_building_4),
        ("building_5_e",  build_building_5),
        ("skybridges",    build_skybridges),
        ("site_plaza",    build_site_and_plaza),
    ]

    collections_map = {}
    for col_name, build_fn in col_names:
        col = bpy.data.collections.new(col_name)
        scene.collection.children.link(col)
        collections_map[col_name] = col
        builder = MeshBucketBuilder(mats, col)
        build_fn(builder)
        builder.finalize(col_name)

    cam1, cam2, cam3 = setup_lighting_and_cameras(scene)

    mesh_objs, total_verts, total_tris = count_mesh_stats()
    print(f"=== CAMPUS PBR BUILD COMPLETE ===")
    print(f"Mesh Objects : {mesh_objs}")
    print(f"Total Verts  : {total_verts}")
    print(f"Total Tris   : {total_tris}")
    print(f"Materials    : {len(mats)}")
    print(f"Packed Imgs  : {len(bpy.data.images)}")

    bpy.ops.wm.save_as_mainfile(filepath=BLEND_OUT)
    print(f"Saved .blend : {BLEND_OUT}")

    if EXPORT_GLTF:
        export_campus_glbs(collections_map)
        print(f"Exported GLB : {GLB_MASTER} ({os.path.getsize(GLB_MASTER) / 1024:.1f} KB)")

    if RENDER_PREVIEWS:
        render_low_quality_previews(scene, cam1, cam2, cam3)
        print(f"Rendered     : {PREVIEW_MAIN}")
        print(f"Rendered     : {PREVIEW_ALT}")
        print(f"Rendered     : {PREVIEW_CLOSEUP}")


if __name__ == "__main__":
    main()
