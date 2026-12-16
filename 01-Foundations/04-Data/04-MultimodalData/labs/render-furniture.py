"""Run with Blender 4.3 --background --factory-startup --python render-furniture.py -- OUTPUT_DIR."""
import sys
from pathlib import Path
import bpy
from mathutils import Vector
import numpy as np

out = Path(sys.argv[-1]).resolve()
out.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 6
scene.cycles.use_denoising = True
scene.render.resolution_percentage = 100
scene.render.resolution_x = 720
scene.render.resolution_y = 640
scene.world = bpy.data.worlds.new("Studio")
scene.world.color = (.65, .7, .75)
bpy.context.preferences.filepaths.save_version = 0

def material(name, color):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs['Base Color'].default_value = mat.diffuse_color
    shader.inputs['Roughness'].default_value = .55
    return mat

oak = material("Oak", (.53,.25,.09))
nodes = oak.node_tree.nodes
links = oak.node_tree.links
noise = nodes.new('ShaderNodeTexNoise')
noise.inputs["Scale"].default_value = 5
mapping = nodes.new("ShaderNodeMapping")
mapping.inputs['Scale'].default_value = (.6,9,5)
links.new(nodes.new('ShaderNodeTexCoord').outputs['Generated'], mapping.inputs[0])
links.new(mapping.outputs[0], noise.inputs[0])
ramp = nodes.new('ShaderNodeValToRGB')
ramp.color_ramp.elements[0].color = (.095,.032,.006,1)
ramp.color_ramp.elements[1].color = (.8,.46,.21,1)
links.new(noise.outputs[0], ramp.inputs[0])
links.new(ramp.outputs[0], nodes['Principled BSDF'].inputs['Base Color'])
bump = nodes.new('ShaderNodeBump')
bump.inputs['Distance'].default_value = .002
links.new(noise.outputs[0],bump.inputs['Height'])
links.new(bump.outputs[0],nodes['Principled BSDF'].inputs['Normal'])
linen = material("Linen",(.8,.65,.45))
teal = material("Teal",(.048,.22,.21))
ivory = material("Ivory",(.83,.8,.72))
rust = material("Clay",(.65,.18,.07))

def group(name):
    obj = bpy.data.objects.new(name,None)
    scene.collection.objects.link(obj)
    return obj

def part(parent,name,pos,size,mat=oak,bevel=.012,angle=0):
    bpy.ops.mesh.primitive_cube_add(location=pos)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    obj.parent = parent
    obj.rotation_euler.x = angle
    obj.data.materials.append(mat)
    edge = obj.modifiers.new("Edge radius","BEVEL")
    edge.width = bevel
    edge.segments = 5
    obj.modifiers.new("Face normals","WEIGHTED_NORMAL")
    return obj

def aim(obj,target):
    obj.rotation_euler = (Vector(target)-obj.location).to_track_quat('-Z','Y').to_euler()

def camera(pos,target,scale):
    cam.location = pos
    aim(cam,target)
    cam.data.ortho_scale = scale
    bpy.context.view_layer.update()

def render(name):
    scene.render.filepath = str(out/(name+'.png'))
    bpy.ops.render.render(write_still=True)

bpy.ops.object.camera_add()
cam = scene.camera = bpy.context.object
cam.data.type = 'ORTHO'
for location,power in [((-2,-3,4),280),((3,1,3),160)]:
    bpy.ops.object.light_add(type='AREA',location=location)
    lamp = bpy.context.object
    lamp.data.energy = power
    lamp.data.size = 3
    aim(lamp,(0,0,.4))

chair = group("Chair")
part(chair,"Seat rail",(0,0,.436),(.54,.53,.052))
part(chair,"Cushion",(0,-.009,.496),(.534,.494,.079),teal,.039)
for x in [-.218,.218]:
    for y in [-.21,.21]:
        part(chair,"Leg",(x,y,.215),(.046,.05,.437),angle=-.09 if y<0 else .09)
    part(chair,"Post",(x,.25,.7),(.048,.045,.56),angle=-.12)
    part(chair,"Stretcher",(x,0,.19),(.023,.45,.027))
for z in [.68,.8,.92]:
    part(chair,"Back slat",(0,.25+(z-.7)*.12,z),(.46,.035,.082),angle=-.12)
camera((1.2,-1.8,1.35),(0,0,.48),1.4)
scene.render.film_transparent = True
bpy.ops.wm.save_as_mainfile(filepath=str(out/'chair.blend'))
render('chair')
# Orthographic depth in metres, sampled from the evaluated meshes.
deps = bpy.context.evaluated_depsgraph_get()
depth = np.full((320,360),np.nan)
for j,i in np.ndindex(depth.shape):
    start = cam.matrix_world @ Vector(((i-179.5)*1.4/360,(159.5-j)*1.4/360,0))
    hit,point,*_ = scene.ray_cast(deps,start,cam.matrix_world.to_3x3() @ Vector((0,0,-1)))
    if hit:
        depth[j,i] = (point-start).length
np.save(out/'depth.npy',depth)
for obj in chair.children:
    wire = obj.modifiers.new("Topology","WIREFRAME")
    wire.thickness = .0018
    obj.data.materials[0] = teal
render('mesh')
for obj in list(chair.children)+[chair]:
    bpy.data.objects.remove(obj,do_unlink=True)
scene.render.film_transparent = False
scene.render.resolution_y = 470
room = group("Living room")
part(room,"Floor",(0,0,-.06),(9,9,.12),ivory)
part(room,"Rug",(0,.15,.003),(2.7,1.66,.006),linen)
part(room,"Sofa base",(0,1.15,.21),(2.32,.87,.4),teal,.09)
for x in [-.54,.54]:
    part(room,"Seat",(x,1.09,.45),(1.07,.76,.17),teal,.07)
    part(room,"Back",(x,1.47,.7),(1.08,.22,.66),teal,.095,-.1)
for x in [-1.1,1.1]:
    part(room,"Arm",(x,1.15,.47),(.22,.92,.52),teal,.095)
part(room,"Pillow",(-.72,1.22,.73),(.4,.19,.41),rust,.09,-.22)
table = group("Coffee table")
table.location.z = .006
part(table,"Top",(0,0,.42),(1.2,.6,.06),bevel=.018)
for x in [-.51,.51]:
    for y in [-.225,.225]:
        part(table,"Rear" if y>0 else "Front",(x,y,.195),(.065,.065,.39))
camera((1.9,-3.6,2.15),(0,.65,.4),3.1)
bpy.ops.wm.save_as_mainfile(filepath=str(out/'room.blend'))
render("complete")
for o in table.children:
    if o.name.startswith('Rear'):
        o.hide_render = True
render("missing")
for o in table.children:
    o.hide_render = True
part(table,'Card',(0,0,.225),(1.2,.002,.45))
render('card')
bpy.ops.wm.open_mainfile(filepath=str(out/'room.blend'))
top = bpy.data.objects['Top']
top.location.x += .05
bpy.ops.wm.save_as_mainfile(filepath=str(out/'edit.blend'))
bpy.ops.wm.open_mainfile(filepath=str(out/'edit.blend'))
assert abs(bpy.data.objects['Top'].location.x-.05)<1e-6
print("EDIT_RELOAD_PASS")

# Sample the actual chair shader on a flat swatch.
bpy.ops.wm.open_mainfile(filepath=str(out/'chair.blend'))
scene = bpy.context.scene
for obj in bpy.data.objects['Chair'].children:
    obj.hide_render = True
bpy.ops.mesh.primitive_plane_add(size=2)
plane = bpy.context.object
oak = bpy.data.materials['Oak']
plane.data.materials.append(oak)
scene.camera.location = (0,0,2)
scene.camera.rotation_euler = (0,0,0)
scene.camera.data.ortho_scale = 1.98
scene.render.resolution_x,scene.render.resolution_y = 440,100
nodes,links = oak.node_tree.nodes, oak.node_tree.links
emit = nodes.new("ShaderNodeEmission")
links.new(emit.outputs[0],nodes['Material Output'].inputs[0])
links.new(nodes['Color Ramp'].outputs[0],emit.inputs[0])
render("base")
links.remove(emit.inputs[0].links[0])
emit.inputs[0].default_value = (.55,.55,.55,1)
render("rough")
normal = nodes.new('ShaderNodeVectorMath')
normal.operation = 'MULTIPLY_ADD'
normal.inputs[1].default_value = (.5,.5,.5)
normal.inputs[2].default_value = (.5,.5,.5)
links.new(nodes['Bump'].outputs[0],normal.inputs[0])
links.new(normal.outputs[0],emit.inputs[0])
render("normal")
