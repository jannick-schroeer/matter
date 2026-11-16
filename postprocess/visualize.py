import bpy
import csv
import math
import numpy as np
from pathlib import Path


class Visualizer:
    """
    Visualizer for Matter simulations in Blender.

    Usage:
    1. Open Blender -> Scripting workspace
    2. Open this file and edit the class-level path variables below
    3. Run Script
    4. Play the timeline; use Render -> Render Animation
    """

    # Paths
    repo_path = Path("/home/jannick/Projects/ETH/PBSCG/matter")
    output_dir = repo_path / "output" / "box_drop"
    particle_pattern = "particles_f{frame}.ply"
    rigid_csv = output_dir / "rigid_movable_box.csv"

    # Object names
    box_object_name = "MatterBox"
    points_object_name = "MatterParticles"
    instance_object_name = "MatterParticleInstance"

    # Display settings
    particle_radius = 0.012

    # Internal state
    frames = None
    rigid = None
    cache = None
    current_frame = 0
    n_particles = 0
    points = None
    box = None

    def __init__(self):
        self.frames = []
        self.rigid = {}
        self.cache = {}


    # Discovery
    def find_particle_frames(self) -> list:
        """
        Glob the output directory for particle PLY files.

        @return: Sorted list of integer frame indices.
        """
        frames = []
        for p in self.output_dir.glob("particles_f*.ply"):
            try:
                frames.append(int(p.stem.split("particles_f")[1]))
            except ValueError:
                pass
        return sorted(frames)


    # I/O
    def read_matter_ply_coords(self, path: Path) -> list:
        """
        Parse a binary little-endian Matter PLY and return flat Blender-space
        vertex coordinates, remapping between the two right-handed frames:

        Matter EUS (+X East, +Y Up, +Z South)
        Blender ENU (+X East, +Y North, +Z Up)

        Both right-handed, East is shared, so Up North/South swap

        @param path: Path to the .ply file.
        @return: Flat float list of length n_particles * 3.
        """
        data = path.read_bytes()
        marker = b"end_header\n"
        split = data.find(marker)
        if split < 0:
            marker = b"end_header\r\n"
            split = data.find(marker)
        header = data[: split + len(marker)].decode("ascii", errors="replace")
        body = data[split + len(marker) :]

        n_vertex = None
        props = []
        in_vertex = False
        for line in header.splitlines():
            if line.startswith("element vertex"):
                n_vertex = int(line.split()[-1])
                in_vertex = True
                continue
            if line.startswith("element"):
                in_vertex = False
            if in_vertex and line.startswith("property"):
                parts = line.split()
                props.append((parts[1], parts[2]))

        np_type_map = {
            "float": "<f4", "float32": "<f4",
            "double": "<f8", "float64": "<f8",
            "int": "<i4", "uint": "<u4", "uchar": "u1",
        }
        dtype = np.dtype([(name, np_type_map[t]) for t, name in props])

        verts = np.frombuffer(body, dtype=dtype, count=n_vertex)

        x = verts["x"].astype(np.float64)
        y = verts["y"].astype(np.float64)
        z = verts["z"].astype(np.float64) if "z" in verts.dtype.names else np.zeros(n_vertex)

        matter_xyz = np.column_stack([x, y, z])

        # Permutation matrix
        remap = np.array([
            [1, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
        ], dtype=np.float64)

        blender_xyz = matter_xyz @ remap.T
        return blender_xyz.ravel().tolist()

    def load_rigid_csv(self) -> dict:
        """
        Read the rigid-body pose CSV produced by saveRigidBodies().

        @return: Dict mapping integer frame -> row dict.
        """
        rows = {}
        with self.rigid_csv.open(newline="") as f:
            for row in csv.DictReader(f):
                rows[int(float(row["frame"]))] = row
        return rows


    # Scene setup helpers
    def get_or_create_material(self, name: str, color: tuple):
        """
        Get or create a Principled BSDF material.

        @param name: Material data-block name.
        @param color: (R, G, B, A) tuple.
        @return: bpy.types.Material
        """
        mat = bpy.data.materials.get(name)
        if mat is None:
            mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = color
        mat.diffuse_color = color
        return mat

    def remove_object(self, name: str):
        """
        Remove a Blender object and its mesh data-block by name.

        @param name: Object name to remove.
        """
        obj = bpy.data.objects.get(name)
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)

    def get_or_create_box(self) -> object:
        """
        Create (or delete and create) the rigid-box mesh object.

        @return: bpy.types.Object
        """
        self.remove_object(self.box_object_name)
        mesh = bpy.data.meshes.new(self.box_object_name + "Mesh")

        # Side length of the box
        s = 0.5

        # Define the vertices of the box
        verts = [
            (-s, -s, -s), # bottom left front
            (s, -s, -s), # bottom right front
            (s, s, -s), # top right front
            (-s, s, -s), # top left front
            (-s, -s,  s), # bottom left back
            (s, -s,  s), # bottom right back
            (s, s,  s), # top right back
            (-s, s,  s), # top left back
        ]

        # Faces are defined by the vertices in counter-clockwise order
        faces = [
            (0, 1, 2, 3), # bottom face
            (4, 5, 6, 7), # top face
            (0, 1, 5, 4), # left face
            (2, 3, 7, 6), # right face
            (0, 3, 7, 4), # front face
            (1, 2, 6, 5), # back face
        ]

        # Create the mesh
        mesh.from_pydata(verts, [], faces)
        mesh.update()

        # Create the object and link it to the collection
        obj = bpy.data.objects.new(self.box_object_name, mesh)
        bpy.context.collection.objects.link(obj)

        # Add the material
        obj.data.materials.append(
            self.get_or_create_material(
                self.box_object_name + "Mat", 
                (0.85, 0.25, 0.1, 1.0)
            )
        ) # Red color
        return obj

    def create_hidden_instance_sphere(self) -> object:
        """
        Create a hidden icosphere used as the particle instance source.

        @return: bpy.types.Object
        """
        self.remove_object(self.instance_object_name)
        bpy.ops.mesh.primitive_ico_sphere_add(
            subdivisions=1, radius=self.particle_radius, location=(0, 0, 0)
        )

        # Set the object name and hide it in the viewport and render
        obj = bpy.context.active_object
        obj.name = self.instance_object_name
        obj.hide_render = True
        obj.hide_viewport = True
        obj.data.materials.append(
            self.get_or_create_material(
                self.instance_object_name + "Mat", 
                (0.2, 0.45, 0.95, 1.0) # Blue color
            )
        )
        return obj

    def get_or_create_points(self, num_vertices: int) -> object:
        """
        Create (or delete and create) the particle mesh object with n vertices.

        @param num_vertices: Number of vertices.
        @return: bpy.types.Object
        """
        self.remove_object(self.points_object_name)
        mesh = bpy.data.meshes.new(self.points_object_name + "Mesh")
        mesh.vertices.add(num_vertices)
        obj = bpy.data.objects.new(self.points_object_name, mesh)
        bpy.context.collection.objects.link(obj)
        return obj

    def add_instance_geonodes(self, points_obj: object, instance_obj: object):
        """
        Attach a Geometry Nodes modifier that instances the sphere on every vertex.

        @param points_obj:   The particle mesh object.
        @param instance_obj: The hidden icosphere to instance.
        """
        for mod in list(points_obj.modifiers):
            if mod.name.startswith("MatterPoints"):
                points_obj.modifiers.remove(mod)
        
        # Remove the old node group
        old_ng = bpy.data.node_groups.get("MatterPointsGN")
        if old_ng is not None:
            bpy.data.node_groups.remove(old_ng)

        # Create the new node group
        ng = bpy.data.node_groups.new("MatterPointsGN", "GeometryNodeTree")

        # Socket API differs between Blender 3.x and 4.x
        if hasattr(ng, "interface"):
            ng.interface.new_socket(name="Geometry", in_out="INPUT",  socket_type="NodeSocketGeometry")
            ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        else:
            ng.inputs.new("NodeSocketGeometry", "Geometry")
            ng.outputs.new("NodeSocketGeometry", "Geometry")


        nodes, links = ng.nodes, ng.links
        n_in  = nodes.new("NodeGroupInput");  n_in.location  = (-400, 0)
        n_out = nodes.new("NodeGroupOutput"); n_out.location = ( 400, 0)

        # Create the nodes
        to_points = nodes.new("GeometryNodeMeshToPoints"); to_points.location = (-160, 0)
        obj_info  = nodes.new("GeometryNodeObjectInfo");   obj_info.location  = (-160, -200)
        instancer = nodes.new("GeometryNodeInstanceOnPoints"); instancer.location = (120, 0)

        # Set the transform space
        obj_info.transform_space = "ORIGINAL"
        obj_info.inputs[0].default_value = instance_obj

        # Create the links
        links.new(n_in.outputs[0],           to_points.inputs["Mesh"])
        links.new(to_points.outputs["Points"], instancer.inputs["Points"])
        links.new(obj_info.outputs["Geometry"], instancer.inputs["Instance"])
        links.new(instancer.outputs["Instances"], n_out.inputs[0])

        mod = points_obj.modifiers.new("MatterPoints", "NODES")
        mod.node_group = ng


    # Per-frame updates
    def update_particles(self, frame: int):
        """
        Swap vertex coordinates from the preloaded cache for the given frame.

        @param frame: Simulation frame index.
        """
        coords = self.cache.get(frame)
        if coords is None or self.points is None:
            return

        # Update the points
        self.points.data.vertices.foreach_set("co", coords)
        self.points.data.update()

    def update_box(self, row: dict):
        """
        Apply pose from a rigid CSV row to the box object.

        @param row: Dict of CSV column name -> value string.
        """
        if self.box is None:
            return

        # Get the pose from the CSV row
        cx = float(row["cx"])
        cy = float(row["cy"])
        cz = float(row.get("cz", 0.0))
        sx = float(row["sx"])
        sy = float(row["sy"])
        sz = float(row.get("sz", sx))
        theta = float(row["orientation"]) if "orientation" in row else 0.0

        # Matter EUS -> Blender ENU
        self.box.location = (cx, cz, cy)
        self.box.scale = (sx, sz, sy)
        self.box.rotation_mode = "XYZ"
        self.box.rotation_euler = (0.0, 0.0, theta)


    # Main entry points
    def setup(self):
        """
        Discover frames, preload all PLYs into RAM, build Blender objects,
        configure the scene, and register the frame-change handler.
        """
        frames = self.find_particle_frames()
        if not frames:
            raise RuntimeError(f"No particles_f*.ply found in {self.output_dir}")

        print(f"[matter] Preloading {len(frames)} frames ...")
        n = None
        for i, f in enumerate(frames):
            coords = self.read_matter_ply_coords(
                self.output_dir / self.particle_pattern.format(frame=f)
            )
            self.cache[f] = coords
            if n is None:
                n = len(coords) // 3
            if (i + 1) % 10 == 0 or i == len(frames) - 1:
                print(f"[matter]   {i + 1}/{len(frames)}")

        self.frames = frames
        self.rigid = self.load_rigid_csv() if self.rigid_csv.is_file() else {}

        # Build objects
        points = self.get_or_create_points(n)
        sphere = self.create_hidden_instance_sphere()
        self.add_instance_geonodes(points, sphere)
        self.points = points
        self.box = self.get_or_create_box()
        self.n_particles = n

        # Render frame range
        scene = bpy.context.scene
        scene.frame_start = frames[0]
        scene.frame_end = frames[-1]
        scene.frame_current = frames[0]
        scene.render.fps = 20
        try:
            scene.render.engine = "BLENDER_EEVEE"
        except TypeError:
            try:
                scene.render.engine = "BLENDER_EEVEE_NEXT"
            except TypeError:
                pass

        # Initial display
        self.update_particles(frames[0])
        if self.rigid:
            first_row = self.rigid.get(frames[0], next(iter(self.rigid.values())))
            self.update_box(first_row)

        print(f"[matter] Ready: {n} particles, frames {frames[0]}..{frames[-1]}")
        print("[matter] Tip: use Render -> Render Animation (EEVEE) or")
        print("[matter]      View3D -> View -> Viewport Render Animation for a quick preview.")

    def on_frame_change(self, scene):
        """
        Frame-change handler registered with bpy.app.handlers.

        @param scene: The current bpy.types.Scene.
        """
        if not self.frames:
            return
        f = int(scene.frame_current)
        f = max(self.frames[0], min(self.frames[-1], f))
        self.update_particles(f)
        row = self.rigid.get(f)
        if row is not None:
            self.update_box(row)

    def register(self):
        """Register the frame-change handler, removing any previous instance."""
        handlers = bpy.app.handlers.frame_change_post
        for h in list(handlers):
            if getattr(h, "_matter_viz", False):
                handlers.remove(h)
        cb = self.on_frame_change
        cb._matter_viz = True
        handlers.append(cb)

 
if __name__ == "__main__":
    viz = Visualizer()
    viz.setup()
    viz.register()
    viz.on_frame_change(bpy.context.scene)
