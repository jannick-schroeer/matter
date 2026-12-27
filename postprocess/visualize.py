import bpy
import csv
import json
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
    output_dir = repo_path / "output" / "cube_edge_impact"
    particle_pattern = "particles_f{frame}.ply"

    # Object names
    points_object_name = "MatterParticles"
    instance_object_name = "MatterParticleInstance"
    box_object_name = "MatterBox"

    # Display settings
    particle_radius = 0.012

    # Internal state
    frames = None
    cache = None
    n_particles = 0
    points = None

    # Populated from objects.json
    rigid_objects = None
    rigid_data = None
    manifest = None

    def __init__(self):
        self.frames = []
        self.cache = {}
        self.rigid_objects = {}
        self.rigid_data = {}
        self.manifest = []


    # Discovery
    def find_particle_frames(self) -> list:
        """
        Glob the output directory for particle PLY files.

        @return: Sorted list of integer frame indices.
        """
        frames = []
        
        for p in self.output_dir.glob("particles_f*.ply"):
            if p.stat().st_size == 0:
                continue

            try:
                frames.append(int(p.stem.split("particles_f")[1]))
            except ValueError:
                pass

        return sorted(frames)

    def load_manifest(self) -> list:
        """
        Parse ``objects.json`` written once by the simulator at frame 0.

        @return: List of dicts, one per movable object (keys: name, type, ...).
        """
        path = self.output_dir / "objects.json"

        if not path.is_file():
            print(f"[matter] Warning: {path} not found — no rigid bodies loaded")
            return []

        with path.open() as f:
            data = json.load(f)

        return data.get("objects", [])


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
        raw = path.read_bytes()

        # Locate end_header; tinyply writes \n, Windows editors may produce \r\n.
        split = -1

        for end_tag in (b"end_header\n", b"end_header\r\n"):
            split = raw.find(end_tag)
            if split >= 0:
                marker = end_tag
                break
        
        if split < 0:
            raise RuntimeError(
                f"[matter] 'end_header' marker not found in {path}. "
                f"First 200 bytes: {raw[:200]!r}"
            )

        header = raw[: split + len(marker)].decode("ascii", errors="replace")
        body = raw[split + len(marker):]

        n_vertex = None
        props = []
        in_vertex = False
        for line in header.splitlines():
            line = line.rstrip("\r")
            if line.startswith("element vertex"):
                n_vertex = int(line.split()[-1])
                in_vertex = True
                continue
            if line.startswith("element"):
                in_vertex = False
            if in_vertex and line.startswith("property"):
                parts = line.split()
                props.append((parts[1], parts[2]))

        if n_vertex is None:
            raise RuntimeError(
                f"[matter] 'element vertex' not found in header of {path}.\n"
                f"Header was:\n{header}"
            )

        # numpy dtype map (little-endian)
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

    def load_rigid_csv(self, name: str) -> dict:
        """
        Read the rigid-body pose CSV produced by saveRigidBodies().

        @param name: Object name for example rigid_<name>.csv
        @return: Dict mapping integer frame -> csv row dict.
        """
        path = self.output_dir / f"rigid_{name}.csv"

        if not path.is_file():
            print(f"[matter] Warning: {path} not found")
            return {}

        rows = {}

        with path.open(newline="") as f:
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

    def create_box_object(self, entry: dict) -> object:
        """
        Build a unit-cube Blender mesh for a ``box`` manifest entry.
        Scale is applied each frame via ``update_rigid_object``.

        @param entry: Manifest dict with keys ``name`` and ``size``.
        @return: bpy.types.Object
        """
        blender_name = f"Matter_{entry['name']}"
        self.remove_object(blender_name)
        mesh = bpy.data.meshes.new(blender_name + "Mesh")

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
        obj = bpy.data.objects.new(blender_name, mesh)
        bpy.context.collection.objects.link(obj)

        # Add the material
        obj.data.materials.append(
            self.get_or_create_material(
                self.box_object_name + "Mat", 
                (0.85, 0.25, 0.1, 1.0)
            )
        ) # Red color
        return obj

    def create_rigid_object(self, entry: dict) -> object:
        """
        Dispatch to the correct mesh creator based on ``entry['type']``.

        @param entry: One element from the objects.json manifest.
        @return: bpy.types.Object, or None if the type is unknown.
        """
        obj_type = entry.get("type", "")

        if obj_type == "box":
            return self.create_box_object(entry)

        print(f"[matter] Warning: unknown object type '{obj_type}' for '{entry['name']}'")
        
        return None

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

        obj_info.transform_space = "ORIGINAL"
        obj_info.inputs[0].default_value = instance_obj

        # Create the links
        links.new(n_in.outputs[0], to_points.inputs["Mesh"])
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

    def update_rigid_object(self, entry: dict, obj, row: dict):
        """
        Apply pose from a rigid CSV row to a Blender object.
        Dispatches scale/rotation mapping by entry type.

        @param entry: Manifest dict for this object (type, size, ...).
        @param obj:   bpy.types.Object to update.
        @param row:   CSV row dict for the current frame.
        """
        cx = float(row["cx"])
        cy = float(row["cy"])
        cz = float(row.get("cz", 0.0))

        # Matter EUS -> Blender ENU
        obj.location = (cx, cz, cy)
        obj.rotation_mode = "XYZ"

        if entry.get("type") == "box":
            sx = float(row["sx"])
            sy = float(row["sy"])
            sz = float(row.get("sz", sx))
            theta = float(row.get("orientation", 0.0))
            # EUS scale (sx=East, sy=Up, sz=South) -> ENU (sx=East, sz=North, sy=Up)
            obj.scale = (sx, sz, sy)
            obj.rotation_euler = (0.0, 0.0, theta)
        else:
            obj.rotation_euler = (0.0, 0.0, 0.0)


    # Main entry points
    def setup(self):
        """
        Discover frames, preload all PLYs into RAM, build Blender objects,
        configure the scene, and register the frame-change handler.
        """
        frames = self.find_particle_frames()
        has_particles = bool(frames)
        if not has_particles:
            print(f"[matter] No particle PLY files found in {self.output_dir} — rigid bodies only")

        # Load manifest
        self.manifest = self.load_manifest()
        print(f"[matter] Found {len(self.manifest)} rigid object(s) in manifest")

        # Preload particle cache
        n = 0

        if has_particles:
            print(f"[matter] Preloading {len(frames)} frames ...")
            for i, f in enumerate(frames):
                coords = self.read_matter_ply_coords(
                    self.output_dir / self.particle_pattern.format(frame=f)
                )
                self.cache[f] = coords
                if n == 0:
                    n = len(coords) // 3
                if (i + 1) % 10 == 0 or i == len(frames) - 1:
                    print(f"[matter]   {i + 1}/{len(frames)}")

        self.n_particles = n

        # Load rigid CSVs and create Blender objects
        for entry in self.manifest:
            name = entry["name"]
            self.rigid_data[name] = self.load_rigid_csv(name)
            obj = self.create_rigid_object(entry)
            if obj is not None:
                self.rigid_objects[name] = obj
                print(f"[matter] Created rigid object '{obj.name}' (type={entry['type']})")

        # Determine frame range from rigid data if no particles
        if has_particles:
            self.frames = frames
        else:
            all_frames = sorted({f for d in self.rigid_data.values() for f in d})
            self.frames = all_frames if all_frames else [0]

        # Build particle points + GeoNodes
        if has_particles:
            points = self.get_or_create_points(n)
            sphere = self.create_hidden_instance_sphere()
            self.add_instance_geonodes(points, sphere)
            self.points = points

        # Configure scene
        scene = bpy.context.scene
        scene.frame_start = self.frames[0]
        scene.frame_end = self.frames[-1]
        scene.frame_current = self.frames[0]
        scene.render.fps = 20

        try:
            scene.render.engine = "BLENDER_EEVEE"
        except TypeError:
            try:
                scene.render.engine = "BLENDER_EEVEE_NEXT"
            except TypeError:
                pass

        # Initial display
        if has_particles:
            self.update_particles(self.frames[0])

        for entry in self.manifest:
            name = entry["name"]
            obj = self.rigid_objects.get(name)
            data = self.rigid_data.get(name, {})
            if obj and data:
                first_row = data.get(self.frames[0], next(iter(data.values())))
                self.update_rigid_object(entry, obj, first_row)

        print(f"[matter] Ready: {n} particles, {len(self.rigid_objects)} rigid object(s), "
              f"frames {self.frames[0]}..{self.frames[-1]}")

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

        for entry in self.manifest:
            name = entry["name"]
            obj = self.rigid_objects.get(name)
            row = self.rigid_data.get(name, {}).get(f)
            if obj and row:
                self.update_rigid_object(entry, obj, row)

    def register(self):
        """Register the frame-change handler, removing any previous instance."""
        handlers = bpy.app.handlers.frame_change_post
        for h in list(handlers):
            if getattr(h, "_matter_viz", False):
                handlers.remove(h)

        def callback(scene):
            self.on_frame_change(scene)
        callback._matter_viz = True
        handlers.append(callback)

 
if __name__ == "__main__":
    viz = Visualizer()
    viz.setup()
    viz.register()
    viz.on_frame_change(bpy.context.scene)
