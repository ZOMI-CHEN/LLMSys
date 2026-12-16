"""Run in Blender: blender -b --python-exit-code 1 --python blender-camera-case.py."""
import json
import sys
from pathlib import Path

import bpy

output = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else Path.cwd()
output = output.resolve()
output.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=False)
scene = bpy.context.scene
scene.camera.name = "CaseCamera"
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = 640
scene.render.resolution_y = 400
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.display.shading.light = "STUDIO"
scene.display.shading.show_shadows = True
scene.display.shading.show_cavity = True
scene.display.shading.background_type = "WORLD"
scene.display.shading.color_type = "OBJECT"
bpy.data.objects["Cube"].color = (0.16, 0.54, 0.78, 1)
scene.camera.data.lens = 35
scene.render.filepath = str(output / "blender-camera-initial.png")
bpy.ops.render.render(write_still=True)

scene.camera.data.lens = 55
scene.render.filepath = "//blender-camera-final.png"
project = output / "blender-camera-final.blend"
bpy.ops.wm.save_as_mainfile(filepath=str(project), compress=True)
bpy.ops.wm.open_mainfile(filepath=str(project))
scene = bpy.context.scene
assert scene.camera.name == "CaseCamera" and scene.camera.data.lens == 55
bpy.ops.render.render(write_still=True)
summary = {
    "blender_version": bpy.app.version_string,
    "camera": scene.camera.name,
    "lens_mm_before": 35,
    "lens_mm_after_reopen": scene.camera.data.lens,
    "resolution_px": [scene.render.resolution_x, scene.render.resolution_y],
}
(output / "blender-camera-state.json").write_text(json.dumps(summary, indent=2) + "\n")
