import re
import struct
import sys
from pathlib import Path


FRAME_PATTERN = re.compile(r"^(particles|grid|movables)_f(\d+)\.(ply|obj)$")
DEFAULT_OUTPUT_DIRECTORY = Path.cwd() / "output" / "hill_w_mObject"
PLY_TYPES = {
    "char": "b",
    "int8": "b",
    "uchar": "B",
    "uint8": "B",
    "short": "h",
    "int16": "h",
    "ushort": "H",
    "uint16": "H",
    "int": "i",
    "int32": "i",
    "uint": "I",
    "uint32": "I",
    "float": "f",
    "float32": "f",
    "double": "d",
    "float64": "d",
}


def parse_obj_frame(path):
    vertices = []
    faces = []

    with path.open("r", encoding="utf-8") as obj_file:
        for line_number, line in enumerate(obj_file, start=1):
            fields = line.split()
            if not fields or fields[0].startswith("#"):
                continue

            if fields[0] == "v":
                if len(fields) < 4:
                    raise ValueError(f"{path}:{line_number}: expected three vertex coordinates")
                vertices.append(tuple(float(value) for value in fields[1:4]))
            elif fields[0] == "f":
                face = []
                for field in fields[1:]:
                    index = int(field.split("/", 1)[0])
                    if index == 0:
                        raise ValueError(f"{path}:{line_number}: OBJ vertex indices cannot be zero")
                    face.append(index - 1 if index > 0 else len(vertices) + index)
                if len(face) < 3 or any(index < 0 or index >= len(vertices) for index in face):
                    raise ValueError(f"{path}:{line_number}: face has invalid vertex indices")
                faces.append(face)

    if not vertices or not faces:
        raise ValueError(f"{path}: no movable box geometry found")
    return vertices, faces


def find_frame_files(output_directory, kind, extension, first_frame):
    pattern = re.compile(rf"^{kind}_f(\d+)\.{extension}$")
    frame_files = {}
    for path in output_directory.iterdir():
        match = pattern.match(path.name)
        if match:
            frame_files[int(match.group(1))] = path

    if not frame_files:
        raise FileNotFoundError(f"No {kind}_f#.{extension} frames found in {output_directory}")

    frames = sorted(frame_files)
    if frames != list(range(first_frame, frames[-1] + 1)):
        raise ValueError(
            f"{kind} frames must be a contiguous sequence starting at frame {first_frame}"
        )
    return [(frame, frame_files[frame]) for frame in frames]


def parse_ply_points(path, active_grid_only=False):
    with path.open("rb") as ply_file:
        vertex_count = None
        format_name = None
        properties = []
        in_vertex_element = False

        while True:
            line = ply_file.readline()
            if not line:
                raise ValueError(f"{path}: missing end_header")
            fields = line.decode("ascii").strip().split()
            if not fields:
                continue
            if fields[0] == "format":
                format_name = fields[1]
            elif fields[0] == "element":
                in_vertex_element = fields[1] == "vertex"
                if in_vertex_element:
                    vertex_count = int(fields[2])
            elif fields[0] == "property" and in_vertex_element:
                if len(fields) != 3 or fields[1] not in PLY_TYPES:
                    raise ValueError(f"{path}: unsupported vertex property declaration: {' '.join(fields)}")
                properties.append((fields[2], PLY_TYPES[fields[1]]))
            elif fields[0] == "end_header":
                break

        if vertex_count is None:
            raise ValueError(f"{path}: no vertex element found")
        if format_name not in ("binary_little_endian", "binary_big_endian"):
            raise ValueError(f"{path}: expected a binary PLY file, got {format_name!r}")

        property_names = [name for name, _ in properties]
        if "x" not in property_names or "y" not in property_names:
            raise ValueError(f"{path}: vertex data must include x and y coordinates")
        if active_grid_only and "mass" not in property_names:
            raise ValueError(f"{path}: grid vertices must include mass values")

        endian = "<" if format_name == "binary_little_endian" else ">"
        record = struct.Struct(endian + "".join(code for _, code in properties))
        payload = ply_file.read(record.size * vertex_count)
        if len(payload) != record.size * vertex_count:
            raise ValueError(f"{path}: truncated vertex data")

    x_index = property_names.index("x")
    y_index = property_names.index("y")
    z_index = property_names.index("z") if "z" in property_names else None
    mass_index = property_names.index("mass") if active_grid_only else None

    points = []
    for row in record.iter_unpack(payload):
        if mass_index is not None and row[mass_index] <= 0:
            continue
        points.append((row[x_index], row[y_index], row[z_index] if z_index is not None else 0.0))
    return points


def read_simulation_info(output_directory):
    info_path = output_directory / "info.txt"
    lines = info_path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3:
        raise ValueError(f"{info_path}: expected end frame, FPS, and grid spacing")

    fps = float(lines[1])
    dx = float(lines[2])
    if fps <= 0 or dx <= 0:
        raise ValueError(f"{info_path}: FPS and grid spacing must be positive")
    return fps, dx


def output_directory_from_args():
    if "--" not in sys.argv:
        return DEFAULT_OUTPUT_DIRECTORY.resolve()

    arguments = sys.argv[sys.argv.index("--") + 1:]
    if len(arguments) > 1:
        raise ValueError("Pass at most one simulation output directory after '--'")
    if not arguments:
        return DEFAULT_OUTPUT_DIRECTORY.resolve()
    return Path(arguments[0]).expanduser().resolve()


def update_bounds(bounds, points):
    for point in points:
        for axis in range(3):
            bounds[0][axis] = min(bounds[0][axis], point[axis])
            bounds[1][axis] = max(bounds[1][axis], point[axis])


def set_frame_visibility(obj, frame, first_frame, last_frame):
    visibility = {first_frame: 0.0, frame: 1.0}
    if frame < last_frame:
        visibility[frame + 1] = 0.0
    for keyframe, scale in sorted(visibility.items()):
        obj.scale = (scale, scale, scale)
        obj.keyframe_insert(data_path="scale", frame=keyframe)

    for curve in obj.animation_data.action.fcurves:
        for keyframe in curve.keyframe_points:
            keyframe.interpolation = "CONSTANT"


def make_point_material(bpy, name, color):
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*color, 1.0)
    material.use_nodes = True
    material.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = material.diffuse_color
    material.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.6
    return material


def make_point_node_group(bpy, name, radius, material):
    node_group = bpy.data.node_groups.new(name, "GeometryNodeTree")
    node_group.interface.new_socket(
        name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"
    )
    node_group.interface.new_socket(
        name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
    )

    nodes = node_group.nodes
    links = node_group.links
    group_input = nodes.new("NodeGroupInput")
    group_output = nodes.new("NodeGroupOutput")
    mesh_to_points = nodes.new("GeometryNodeMeshToPoints")
    mesh_to_points.mode = "VERTICES"
    ico_sphere = nodes.new("GeometryNodeMeshIcoSphere")
    ico_sphere.inputs["Radius"].default_value = radius
    ico_sphere.inputs["Subdivisions"].default_value = 1
    set_material = nodes.new("GeometryNodeSetMaterial")
    set_material.inputs["Material"].default_value = material
    instance_on_points = nodes.new("GeometryNodeInstanceOnPoints")

    links.new(group_input.outputs["Geometry"], mesh_to_points.inputs["Mesh"])
    links.new(mesh_to_points.outputs["Points"], instance_on_points.inputs["Points"])
    links.new(ico_sphere.outputs["Mesh"], set_material.inputs["Geometry"])
    links.new(set_material.outputs["Geometry"], instance_on_points.inputs["Instance"])
    links.new(instance_on_points.outputs["Instances"], group_output.inputs["Geometry"])
    return node_group


def add_point_frame(bpy, collection, name, points, node_group, frame, first_frame, last_frame):
    mesh = bpy.data.meshes.new(name + "_Points")
    mesh.from_pydata(points, [], [])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    modifier = obj.modifiers.new("Render points", "NODES")
    modifier.node_group = node_group
    set_frame_visibility(obj, frame, first_frame, last_frame)
    return obj


def add_mesh_frame(bpy, collection, frame, vertices, faces, material, first_frame, last_frame):
    mesh = bpy.data.meshes.new(f"MovableGeometry_{frame:04d}")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    mesh.materials.append(material)
    obj = bpy.data.objects.new(f"MovableObjects_{frame:04d}", mesh)
    collection.objects.link(obj)
    set_frame_visibility(obj, frame, first_frame, last_frame)
    return obj


def build_scene(output_directory):
    import bpy
    from mathutils import Vector

    if not output_directory.is_dir():
        raise FileNotFoundError(f"Simulation output directory does not exist: {output_directory}")

    particle_frames = find_frame_files(output_directory, "particles", "ply", 0)
    movable_frames = find_frame_files(output_directory, "movables", "obj", 0)
    grid_frames = []
    try:
        grid_frames = find_frame_files(output_directory, "grid", "ply", 1)
    except FileNotFoundError:
        print(f"Warning: no grid PLY frames found in {output_directory}")

    fps, dx = read_simulation_info(output_directory)
    first_frame = 0
    last_frame = max(particle_frames[-1][0], movable_frames[-1][0])

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    scene = bpy.context.scene
    scene.frame_start = first_frame
    scene.frame_end = last_frame
    scene.render.fps = max(1, round(fps))
    scene.render.fps_base = scene.render.fps / fps
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100

    particles_collection = bpy.data.collections.new("Particles")
    grid_collection = bpy.data.collections.new("Grid")
    movables_collection = bpy.data.collections.new("Movable Objects")
    scene.collection.children.link(particles_collection)
    scene.collection.children.link(grid_collection)
    scene.collection.children.link(movables_collection)

    particle_material = make_point_material(bpy, "Particles", (0.72, 0.28, 0.08))
    grid_material = make_point_material(bpy, "Active Grid Nodes", (0.08, 0.28, 0.72))
    movable_material = make_point_material(bpy, "Movable Box", (0.18, 0.42, 0.72))
    particle_nodes = make_point_node_group(
        bpy, "Particle Point Display", dx * 0.16, particle_material
    )
    grid_nodes = make_point_node_group(
        bpy, "Grid Point Display", dx * 0.08, grid_material
    )

    bounds = [[float("inf")] * 3, [float("-inf")] * 3]
    for frame, path in particle_frames:
        points = parse_ply_points(path)
        update_bounds(bounds, points)
        add_point_frame(
            bpy, particles_collection, f"Particles_{frame:04d}", points,
            particle_nodes, frame, first_frame, last_frame
        )

    for frame, path in grid_frames:
        points = parse_ply_points(path, active_grid_only=True)
        if points:
            update_bounds(bounds, points)
        add_point_frame(
            bpy, grid_collection, f"Grid_{frame:04d}", points,
            grid_nodes, frame, first_frame, last_frame
        )

    for frame, path in movable_frames:
        vertices, faces = parse_obj_frame(path)
        update_bounds(bounds, vertices)
        add_mesh_frame(
            bpy, movables_collection, frame, vertices, faces, movable_material,
            first_frame, last_frame
        )

    minimum, maximum = bounds
    if any(value == float("inf") for value in minimum):
        raise ValueError("No geometry was loaded from the simulation output")
    center = Vector(tuple((minimum[axis] + maximum[axis]) * 0.5 for axis in range(3)))
    extents = [maximum[axis] - minimum[axis] for axis in range(3)]
    extent = max(max(extents), 0.1)

    camera_data = bpy.data.cameras.new("Simulation Camera")
    camera = bpy.data.objects.new("Simulation Camera", camera_data)
    scene.collection.objects.link(camera)
    camera_data.type = "ORTHO"
    is_2d = extents[2] <= extent * 1e-6
    if is_2d:
        aspect = scene.render.resolution_x / scene.render.resolution_y
        camera_data.ortho_scale = max(extents[0], extents[1] * aspect, 0.1) * 1.2
        camera.location = center + Vector((0.0, 0.0, extent * 2.0))
        camera.rotation_euler = (0.0, 0.0, 0.0)
    else:
        camera_data.ortho_scale = extent * 1.8
        direction = Vector((1.0, -1.5, 1.0)).normalized()
        camera.location = center + direction * extent * 2.5
        camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera

    light_data = bpy.data.lights.new("Simulation Light", type="AREA")
    light_data.energy = 1200
    light_data.shape = "DISK"
    light_data.size = extent
    light = bpy.data.objects.new("Simulation Light", light_data)
    scene.collection.objects.link(light)
    light.location = camera.location
    light.rotation_euler = camera.rotation_euler

    scene.frame_set(first_frame)
    blend_path = Path(__file__).resolve().with_name("visualize.blend")
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"Saved Blender scene: {blend_path}")


def main():
    build_scene(output_directory_from_args())


if __name__ == "__main__":
    main()
