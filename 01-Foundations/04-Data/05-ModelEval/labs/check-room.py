"""Blender background script. Pass the output directory of render-furniture.py after --."""
import bpy
from pathlib import Path
import sys
from mathutils import Vector
import math

out = Path(sys.argv[-1]).resolve()
bpy.context.preferences.filepaths.save_version = 0
def load(name):
    bpy.ops.wm.open_mainfile(filepath=str(out/(name+'.blend')))
    return bpy.data.objects["Coffee table"]

def save(name):
    bpy.ops.wm.save_as_mainfile(filepath=str(out/(name+'.blend')))

def render(name):
    bpy.context.scene.render.filepath = str(out/(name+'.png'))
    bpy.ops.render.render(write_still=True)

def bounds(obj):
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return [evaluated.matrix_world @ Vector(v) for v in evaluated.bound_box]

def verify(name):
    table = load(name)
    pts = [p for part in table.children for p in bounds(part)]
    dims = [max(v[i] for v in pts)-min(v[i] for v in pts) for i in range(3)]
    size = all(abs(a-b)<=.01 for a,b in zip(dims,(1.2,.6,.45)))
    feet = sum(min(p.z for p in bounds(part)) < .007 for part in table.children)
    clear = max(v.y for v in pts) < min(v.y for v in bounds(bpy.data.objects['Sofa base']))
    deps = all(img.packed_file or Path(bpy.path.abspath(img.filepath)).is_file()
               for img in bpy.data.images if img.source=='FILE' and img.filepath)
    top = bpy.data.objects.get("Top")
    if top:
        top.location.x += .05
        save(name+'-probe')
        load(name+'-probe')
    editable = bool(top is not None and abs(bpy.data.objects['Top'].location.x-.05)<1e-6)
    print("CHECK",name,size,feet,clear,deps,editable,flush=True)
    return size,feet,clear,deps,editable

table = load("room")
for part in list(table.children):
    if part.name.startswith("Rear"):
        bpy.data.objects.remove(part,do_unlink=True)
save("missing")
render("missing")
table = load("room")
for obj in bpy.data.objects['Living room'].children:
    obj.hide_render = True
scene = bpy.context.scene
scene.render.film_transparent = True
scene.render.resolution_x,scene.render.resolution_y = 960,360
scene.camera.location = (0,-3,.231)
scene.camera.rotation_euler = (math.pi/2,0,0)
scene.camera.data.ortho_scale = 1.201
render("front")
table = load("room")
for part in list(table.children):
    bpy.data.objects.remove(part,do_unlink=True)
bpy.ops.mesh.primitive_plane_add(size=1)
card = bpy.context.object
card.parent = table
card.location.z = .225
card.rotation_euler.x = math.pi/2
card.scale = (1.2,.45,1)
mat = bpy.data.materials.new('Billboard')
mat.use_nodes = True
tex = mat.node_tree.nodes.new('ShaderNodeTexImage')
tex.image = bpy.data.images.load(str(out/'front.png'))
tex.image.pack()
shader = mat.node_tree.nodes['Principled BSDF']
for channel,socket in [('Color','Base Color'),('Alpha','Alpha')]:
    mat.node_tree.links.new(tex.outputs[channel],shader.inputs[socket])
card.data.materials.append(mat)
save("card")
render("card")
load("room")
material = bpy.data.objects['Top'].active_material
texture = material.node_tree.nodes.new('ShaderNodeTexImage')
texture.image = bpy.data.images.load(str(out/'front.png'))
texture.image.filepath = '//absent-wood.png'
material.node_tree.links.new(texture.outputs['Color'],material.node_tree.nodes['Principled BSDF'].inputs['Base Color'])
save('broken')
load('broken')
render('broken')
assert verify('room') == (True,4,True,True,True)
assert verify('missing') == (True,2,True,True,True)
assert verify('card') == (False,1,True,True,False)
assert verify('broken') == (True,4,True,False,True)
