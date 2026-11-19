import hou


particles = hou.node("/obj/particles/file1")
if particles is None:
    raise RuntimeError("Could not find the particle File SOP at /obj/particles/file1")

particle_path = particles.parm("file").unexpandedString()
if "particles_f" not in particle_path or not particle_path.endswith(".ply"):
    raise RuntimeError("The particle File SOP path must use the particles_f...ply sequence")

movable_path = particle_path.replace("particles_f", "movables_f").rsplit(".", 1)[0] + ".obj"
obj = hou.node("/obj")
geometry = hou.node("/obj/movable_objects")
if geometry is None:
    geometry = obj.createNode("geo", "movable_objects")

file_node = geometry.node("animated_movable_boxes")
if file_node is None:
    file_node = geometry.createNode("file", "animated_movable_boxes")

file_node.parm("file").set(movable_path)
file_node.setDisplayFlag(True)
file_node.setRenderFlag(True)
geometry.layoutChildren()
