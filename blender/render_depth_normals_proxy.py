"""
Camera-matched 3D architectural proxy of 12 North Margin St, Boston (North End)
run inside Blender 5.3.0 to render physically accurate:
  1. Metric Depth map -> assets/raw/10_depth.png (16-bit grayscale, near=white, far/sky=black)
  2. Camera-space OpenGL Surface Normal map -> assets/raw/11_normals.png (RGB, +X right, +Y up, +Z toward camera)
  3. Exact 3D Semantic Geometry Masks -> assets/raw/12_geom_masks.png (R=sky, G=road/sidewalk, B=puddle_road)
"""
import bpy
import bmesh
import math
import os
from mathutils import Vector, Euler

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(PROJ, "assets", "raw")
BLENDER_DIR = os.path.join(PROJ, "blender")

W, H = 1344, 756
NEAR_M = 1.5
FAR_M = 55.0
DEPTH_GAMMA = 1.45

for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
for mesh in list(bpy.data.meshes):
    bpy.data.meshes.remove(mesh, do_unlink=True)
for mat in list(bpy.data.materials):
    bpy.data.materials.remove(mat, do_unlink=True)

scene = bpy.context.scene
scene.render.resolution_x = W
scene.render.resolution_y = H
scene.render.resolution_percentage = 100
scene.render.pixel_aspect_x = 1.0
scene.render.pixel_aspect_y = 1.0

scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 4
scene.cycles.use_adaptive_sampling = False
scene.cycles.use_denoising = False
scene.cycles.max_bounces = 0
scene.cycles.diffuse_bounces = 0
scene.cycles.glossy_bounces = 0
scene.cycles.transmission_bounces = 0
scene.cycles.volume_bounces = 0
scene.cycles.transparent_max_bounces = 0

scene.view_settings.view_transform = "Raw"
scene.view_settings.look = "None"
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0

col_cam = bpy.data.collections.new("01_Camera")
col_arch = bpy.data.collections.new("02_NorthMargin_Proxy")
scene.collection.children.link(col_cam)
scene.collection.children.link(col_arch)

def link_obj(obj, col):
    col.objects.link(obj)
    return obj

cam_data = bpy.data.cameras.new("NorthEnd_Camera")
cam_data.lens = 35.0
cam_data.sensor_width = 36.0
cam_data.clip_start = 0.1
cam_data.clip_end = 150.0
cam_obj = bpy.data.objects.new("NorthEnd_Camera", cam_data)
cam_obj.location = Vector((0.0, 0.0, 1.6))
cam_obj.rotation_euler = Euler((math.radians(95.2), 0.0, 0.0), "XYZ")
link_obj(cam_obj, col_cam)
scene.camera = cam_obj

bpy.context.view_layer.update()
cam_mat = cam_obj.matrix_world
cam_origin = cam_mat.translation
cam_right = cam_mat.to_3x3() @ Vector((1, 0, 0))
cam_up = cam_mat.to_3x3() @ Vector((0, 1, 0))
cam_fwd = cam_mat.to_3x3() @ Vector((0, 0, -1))

aspect = W / H
tan_hx = (cam_data.sensor_width * 0.5) / cam_data.lens
tan_hy = tan_hx / aspect

def ray_dir(u, v):
    ndc_x = 2.0 * u - 1.0
    ndc_y = 1.0 - 2.0 * v
    return (cam_fwd + cam_right * (ndc_x * tan_hx) + cam_up * (ndc_y * tan_hy)).normalized()

def hit_ground(u, v, z_plane=0.0):
    d = ray_dir(u, v)
    t = (z_plane - cam_origin.z) / d.z
    return cam_origin + d * t

def hit_plane(u, v, p0, n):
    d = ray_dir(u, v)
    t = (p0 - cam_origin).dot(n) / d.dot(n)
    return cam_origin + d * t

# Calibrate right-side red-brick street wall plane on sidewalk z=0.14
p_wall_near = hit_ground(0.98, 0.815, 0.14)
p_wall_far = hit_ground(0.38, 0.715, 0.14)
wall_dir = (p_wall_far - p_wall_near)
wall_dir.z = 0.0
wall_dir.normalize()
wall_normal = Vector((-wall_dir.y, wall_dir.x, 0.0)).normalized()
if wall_normal.x > 0:
    wall_normal = -wall_normal

def make_extruded_wall(name, p0, p1, z0, z1, thickness, normal_dir, role="building"):
    bm = bmesh.new()
    v0 = bm.verts.new(Vector((p0.x, p0.y, z0)))
    v1 = bm.verts.new(Vector((p1.x, p1.y, z0)))
    v2 = bm.verts.new(Vector((p1.x, p1.y, z1)))
    v3 = bm.verts.new(Vector((p0.x, p0.y, z1)))
    f = bm.faces.new((v0, v1, v2, v3))
    res = bmesh.ops.extrude_face_region(bm, geom=[f])
    verts_ext = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=verts_ext, vec=-normal_dir * thickness)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj["role"] = role
    return link_obj(obj, col_arch)

# 1. Wet Cracked Asphalt Road Plane (z = 0.0)
bm = bmesh.new()
bm.faces.new((
    bm.verts.new((-22.0, 1.5, 0.0)),
    bm.verts.new((22.0, 1.5, 0.0)),
    bm.verts.new((22.0, 56.0, 0.0)),
    bm.verts.new((-22.0, 56.0, 0.0)),
))
road_mesh = bpy.data.meshes.new("Asphalt_Road")
bm.to_mesh(road_mesh); bm.free()
road_obj = link_obj(bpy.data.objects.new("Asphalt_Road", road_mesh), col_arch)
road_obj["role"] = "road"

# 2. Right Sidewalk + Granite Curb (z = 0.0..0.14)
p_curb_near = p_wall_near - wall_dir * 4.5 + wall_normal * 1.48
p_curb_far = p_wall_near + wall_dir * 48.0 + wall_normal * 1.48
make_extruded_wall("Right_Sidewalk", p_curb_near, p_curb_far, 0.0, 0.14, 3.2, wall_normal, role="sidewalk")

# 3. Left Sidewalk Curb (foreground left curve around u=0.0..0.125, v=0.73..0.81)
p_lcurb_near = hit_ground(0.132, 0.775, 0.14)
p_lcurb_far = hit_ground(0.088, 0.720, 0.14)
l_dir = (p_lcurb_far - p_lcurb_near); l_dir.z = 0.0; l_dir.normalize()
make_extruded_wall("Left_Sidewalk", p_lcurb_near - l_dir * 5.0, p_lcurb_near + l_dir * 34.0, 0.0, 0.14, 4.0, -wall_normal, role="sidewalk")

# 4. Right-Side Red-Brick Building Row (tightly stepped roofline matching sky gap in 00_base_lit.png!)
p_segA_start = p_wall_near - wall_dir * 5.0
p_segA_end = hit_plane(0.312, 0.695, p_wall_near, wall_normal)
p_roof_A = hit_plane(0.312, 0.0, p_wall_near, wall_normal)
make_extruded_wall("Right_Brick_Row_Near", p_segA_start, p_segA_end, 0.14, max(p_roof_A.z + 1.0, 14.5), 6.0, wall_normal, role="building")

# Segment B: Mid-far buildings (u=0.205..0.312) — roofline slopes cleanly below upper-left sky!
p_segB_end = hit_plane(0.205, 0.680, p_wall_near, wall_normal)
p_roof_B = hit_plane(0.245, 0.185, p_wall_near, wall_normal)
make_extruded_wall("Right_Brick_Row_Mid", p_segA_end, p_segB_end, 0.14, p_roof_B.z, 6.0, wall_normal, role="building")

# Segment C: Far receding North Margin buildings + distant street canyon (u=0.07..0.205)
p_segC_end = p_wall_near + wall_dir * 52.0
p_roof_C = hit_plane(0.175, 0.305, p_wall_near, wall_normal)
make_extruded_wall("Right_Brick_Row_Far", p_segB_end, p_segC_end, 0.14, p_roof_C.z, 6.0, wall_normal, role="building")

# Distant street-end building block behind curving road (u=0.06..0.21, v=0.42..0.69) at ~46m depth
p_far_L = hit_ground(0.06, 0.685, 0.0)
p_far_R = hit_ground(0.21, 0.685, 0.0)
p_far_top = hit_plane(0.14, 0.42, p_far_L, Vector((0, -1, 0)))
make_extruded_wall("Distant_Street_Buildings", p_far_L, p_far_R, 0.0, max(p_far_top.z, 11.0), 4.0, Vector((0, -1, 0)), role="building")

# Mid-left leafy street tree line covering ONLY u=0.068..0.205, v=0.335..0.665 (flat distant backdrop, no sphere artifact!)
bm = bmesh.new()
tree_pts_uv = [
    (0.068, 0.665), (0.205, 0.665),
    (0.205, 0.365), (0.165, 0.340), (0.125, 0.335), (0.092, 0.360), (0.068, 0.395),
]
tverts = [bm.verts.new(cam_origin + ray_dir(u, v) * 35.0) for (u, v) in tree_pts_uv]
bm.faces.new(tverts)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
# Ensure facing toward camera (-Y)
for f in bm.faces:
    if f.normal.y > 0:
        f.normal_flip()
tm = bpy.data.meshes.new("MidLeft_Tree_Canopy")
bm.to_mesh(tm); bm.free()
tobj = link_obj(bpy.data.objects.new("MidLeft_Tree_Canopy", tm), col_arch)
tobj["role"] = "building"

# 5. Protruding Faceted Bay Windows along Right Wall
def add_bay_window(name, u_left, u_right, v_bot, v_top, depth_out):
    pL = hit_plane(u_left, 0.5, p_wall_near, wall_normal)
    pR = hit_plane(u_right, 0.5, p_wall_near, wall_normal)
    u_mid = 0.5 * (u_left + u_right)
    pBot = hit_plane(u_mid, v_bot, p_wall_near, wall_normal)
    pTop = hit_plane(u_mid, v_top, p_wall_near, wall_normal)
    z0, z1 = pBot.z, pTop.z
    span = pL - pR
    pR_in = Vector((pR.x, pR.y, 0.0))
    pL_in = Vector((pL.x, pL.y, 0.0))
    pR_out = pR_in + span * 0.18 + wall_normal * depth_out
    pL_out = pL_in - span * 0.18 + wall_normal * depth_out
    bm = bmesh.new()
    pts = [pR_in, pR_out, pL_out, pL_in]
    bot_v = [bm.verts.new(Vector((p.x, p.y, z0))) for p in pts]
    top_v = [bm.verts.new(Vector((p.x, p.y, z1))) for p in pts]
    bm.faces.new(bot_v[::-1])
    bm.faces.new(top_v)
    for i in range(4):
        ni = (i + 1) % 4
        bm.faces.new((bot_v[i], bot_v[ni], top_v[ni], top_v[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh); bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj["role"] = "building"
    return link_obj(obj, col_arch)

add_bay_window("Copper_Bay_Window", 0.778, 0.968, 0.422, -0.04, 0.95)
add_bay_window("Center_Bronze_Bay", 0.453, 0.534, 0.502, -0.04, 0.85)
add_bay_window("MidLeft_Green_Bay", 0.308, 0.358, 0.535, 0.085, 0.72)
add_bay_window("Far_SlateBlue_Bay", 0.210, 0.256, 0.555, 0.215, 0.68)

# 6. Far-Left Foreground Brick Building Corner — precisely pinned so its right corner edge hits u = 0.068!
p_left_edge_far = hit_ground(0.068, 0.758, 0.14)
p_left_edge_near = hit_ground(0.000, 0.790, 0.14)
left_dir = (p_left_edge_far - p_left_edge_near); left_dir.z = 0.0; left_dir.normalize()
left_normal = Vector((left_dir.y, -left_dir.x, 0.0)).normalized()
if left_normal.x < 0:
    left_normal = -left_normal
make_extruded_wall("Left_Foreground_Building", p_left_edge_near - left_dir * 3.0, p_left_edge_far, 0.14, 15.0, 5.0, left_normal, role="building")

# 7. Streetlamp Pole (`NO MARGIN ST`, u=0.625, v_bot=0.808) + Cobra Arm, Bollards, Mailbox
p_pole_base = hit_ground(0.625, 0.808, 0.14)
bm = bmesh.new()
bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=16, radius1=0.10, radius2=0.075, depth=6.4)
bmesh.ops.translate(bm, verts=bm.verts, vec=Vector((p_pole_base.x, p_pole_base.y, 0.14 + 3.2)))
pole_mesh = bpy.data.meshes.new("NoMargin_Streetlamp_Pole")
bm.to_mesh(pole_mesh); bm.free()
pole_obj = link_obj(bpy.data.objects.new("NoMargin_Streetlamp_Pole", pole_mesh), col_arch)
pole_obj["role"] = "prop"

# Bollards
for idx, (bu, bv) in enumerate([(0.688, 0.832), (0.778, 0.852)]):
    pb = hit_ground(bu, bv, 0.14)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=14, radius1=0.088, radius2=0.072, depth=0.92)
    bmesh.ops.translate(bm, verts=bm.verts, vec=Vector((pb.x, pb.y, 0.14 + 0.46)))
    bm_mesh = bpy.data.meshes.new(f"Bollard_{idx}")
    bm.to_mesh(bm_mesh); bm.free()
    bobj = link_obj(bpy.data.objects.new(f"Bollard_{idx}", bm_mesh), col_arch)
    bobj["role"] = "prop"

# Mailbox
pm = hit_ground(0.422, 0.742, 0.14)
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=1.0)
bmesh.ops.scale(bm, verts=bm.verts, vec=Vector((0.52, 0.52, 1.24)))
bmesh.ops.translate(bm, verts=bm.verts, vec=Vector((pm.x, pm.y, 0.14 + 0.62)))
mm = bpy.data.meshes.new("Sidewalk_Mailbox")
bm.to_mesh(mm); bm.free()
mobj = link_obj(bpy.data.objects.new("Sidewalk_Mailbox", mm), col_arch)
mobj["role"] = "prop"

# 8. Parked Black Sedan on left curb (u ~ 0.135, v_bot ~ 0.735)
p_car = hit_ground(0.135, 0.735, 0.0)
def make_car_box(name, loc, scale, yaw_deg):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh); bm.free()
    obj = link_obj(bpy.data.objects.new(name, mesh), col_arch)
    obj.location = loc
    obj.scale = scale
    obj.rotation_euler = Euler((0, 0, math.radians(yaw_deg)), "XYZ")
    obj["role"] = "prop"
    return obj

make_car_box("Parked_Sedan_Body", Vector((p_car.x, p_car.y + 1.8, 0.64)), Vector((1.88, 4.5, 1.28)), -13.0)
make_car_box("Parked_Sedan_Cabin", Vector((p_car.x + 0.06, p_car.y + 2.0, 1.32)), Vector((1.50, 2.2, 0.52)), -13.0)

print(f"Built {len(col_arch.objects)} calibrated 3D North Margin St proxy objects.")

# --- WORLD SETUP ---
world = bpy.data.worlds.new("PassWorld")
scene.world = world
wtree = world.node_tree
wtree.nodes.clear()
w_bg = wtree.nodes.new("ShaderNodeBackground")
w_out = wtree.nodes.new("ShaderNodeOutputWorld")
wtree.links.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

def set_world_color(rgba):
    w_bg.inputs["Color"].default_value = rgba
    w_bg.inputs["Strength"].default_value = 1.0

def assign_mat_all(mat):
    for obj in col_arch.objects:
        if obj.type == "MESH":
            obj.data.materials.clear()
            obj.data.materials.append(mat)

# PASS 1: METRIC DEPTH MAP -> assets/raw/10_depth.png (16-bit grayscale)
mat_depth = bpy.data.materials.new("Depth_Metric_Mat")
nt = mat_depth.node_tree
nt.nodes.clear()
n_cam = nt.nodes.new("ShaderNodeCameraData")
n_sub = nt.nodes.new("ShaderNodeMath"); n_sub.operation = "SUBTRACT"; n_sub.inputs[1].default_value = NEAR_M
n_div = nt.nodes.new("ShaderNodeMath"); n_div.operation = "DIVIDE"; n_div.inputs[1].default_value = FAR_M - NEAR_M; n_div.use_clamp = True
n_pow = nt.nodes.new("ShaderNodeMath"); n_pow.operation = "POWER"; n_pow.inputs[1].default_value = 1.0 / DEPTH_GAMMA; n_pow.use_clamp = True
n_inv = nt.nodes.new("ShaderNodeMath"); n_inv.operation = "SUBTRACT"; n_inv.inputs[0].default_value = 1.0; n_inv.use_clamp = True
n_comb = nt.nodes.new("ShaderNodeCombineColor")
n_em = nt.nodes.new("ShaderNodeEmission")
n_out = nt.nodes.new("ShaderNodeOutputMaterial")

nt.links.new(n_cam.outputs["View Z Depth"], n_sub.inputs[0])
nt.links.new(n_sub.outputs[0], n_div.inputs[0])
nt.links.new(n_div.outputs[0], n_pow.inputs[0])
nt.links.new(n_pow.outputs[0], n_inv.inputs[1])
nt.links.new(n_inv.outputs[0], n_comb.inputs["Red"])
nt.links.new(n_inv.outputs[0], n_comb.inputs["Green"])
nt.links.new(n_inv.outputs[0], n_comb.inputs["Blue"])
nt.links.new(n_comb.outputs["Color"], n_em.inputs["Color"])
nt.links.new(n_em.outputs["Emission"], n_out.inputs["Surface"])

assign_mat_all(mat_depth)
set_world_color((0.0, 0.0, 0.0, 1.0))

scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.color_depth = "16"
scene.render.filepath = os.path.join(RAW_DIR, "10_depth.png")
bpy.ops.render.render(write_still=True)

# PASS 2: CAMERA-SPACE SURFACE NORMALS -> assets/raw/11_normals.png
# Convert WORLD normal -> CAMERA space, negate Z so +Z faces TOWARD camera (OpenGL/WebGL convention!)
mat_norm = bpy.data.materials.new("CameraSpace_Normal_Mat")
nt = mat_norm.node_tree
nt.nodes.clear()
n_geo = nt.nodes.new("ShaderNodeNewGeometry")
n_xf = nt.nodes.new("ShaderNodeVectorTransform")
n_xf.vector_type = "NORMAL"
n_xf.convert_from = "WORLD"
n_xf.convert_to = "CAMERA"
n_flip = nt.nodes.new("ShaderNodeVectorMath"); n_flip.operation = "MULTIPLY"; n_flip.inputs[1].default_value = (1.0, 1.0, -1.0)
n_scale = nt.nodes.new("ShaderNodeVectorMath"); n_scale.operation = "SCALE"; n_scale.inputs["Scale"].default_value = 0.5
n_add = nt.nodes.new("ShaderNodeVectorMath"); n_add.operation = "ADD"; n_add.inputs[1].default_value = (0.5, 0.5, 0.5)
n_em = nt.nodes.new("ShaderNodeEmission")
n_out = nt.nodes.new("ShaderNodeOutputMaterial")

nt.links.new(n_geo.outputs["Normal"], n_xf.inputs["Vector"])
nt.links.new(n_xf.outputs["Vector"], n_flip.inputs[0])
nt.links.new(n_flip.outputs["Vector"], n_scale.inputs[0])
nt.links.new(n_scale.outputs["Vector"], n_add.inputs[0])
nt.links.new(n_add.outputs["Vector"], n_em.inputs["Color"])
nt.links.new(n_em.outputs["Emission"], n_out.inputs["Surface"])

assign_mat_all(mat_norm)
set_world_color((0.5, 0.5, 1.0, 1.0))

scene.render.image_settings.color_depth = "8"
scene.render.filepath = os.path.join(RAW_DIR, "11_normals.png")
bpy.ops.render.render(write_still=True)

# PASS 3: SEMANTIC GEOMETRY MASKS -> assets/raw/12_geom_masks.png
def make_const_mat(name, rgb):
    m = bpy.data.materials.new(name)
    nt = m.node_tree; nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m

m_road = make_const_mat("Mask_Road", (0.0, 1.0, 1.0))
m_sidewalk = make_const_mat("Mask_Sidewalk", (0.0, 0.65, 0.25))
m_solid = make_const_mat("Mask_Solid", (0.0, 0.0, 0.0))

for obj in col_arch.objects:
    role = obj.get("role", "building")
    obj.data.materials.clear()
    if role == "road":
        obj.data.materials.append(m_road)
    elif role == "sidewalk":
        obj.data.materials.append(m_sidewalk)
    else:
        obj.data.materials.append(m_solid)

set_world_color((1.0, 0.0, 0.0, 1.0))
scene.render.filepath = os.path.join(RAW_DIR, "12_geom_masks.png")
bpy.ops.render.render(write_still=True)

bpy.ops.wm.save_as_mainfile(filepath=os.path.join(BLENDER_DIR, "north_end_proxy_3d.blend"))
print("RE-RENDERED REFINED BLENDER 3D PROXY PASSES SUCCESSFULLY!")
