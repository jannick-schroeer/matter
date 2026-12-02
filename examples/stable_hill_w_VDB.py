# Copyright (C) 2026 Lars Blatny. Released under GPL-3.0 license.

from pathlib import Path

import matter
import numpy as np


def load_ply_positions(path):
    with path.open("rb") as ply_file:
        header = []
        while True:
            line = ply_file.readline()
            if not line:
                raise RuntimeError(f"PLY file has no end_header: {path}")
            header.append(line.decode("ascii").strip())
            if line.strip() == b"end_header":
                break

        vertex_count = next(
            int(line.split()[2])
            for line in header
            if line.startswith("element vertex ")
        )
        data = np.fromfile(
            ply_file,
            dtype=np.dtype(
                [
                    ("x", "<f8"),
                    ("y", "<f8"),
                    ("vx", "<f8"),
                    ("vy", "<f8"),
                    ("p", "<f8"),
                    ("q", "<f8"),
                    ("Je", "<f8"),
                    ("Ee", "<f8"),
                    ("Ed", "<f8"),
                    ("eps_pl_vol", "<f8"),
                    ("eps_pl_dev", "<f8"),
                    ("delta_gamma", "<f8"),
                ]
            ),
            count=vertex_count,
        )

    if len(data) != vertex_count:
        raise RuntimeError(
            f"Expected {vertex_count} particles in {path}, read {len(data)}"
        )
    return np.column_stack((data["x"], data["y"]))


sim = matter.Simulation()
if sim.dim != 2:
    raise RuntimeError("This stable hill example requires a 2D Matter build.")

sim.initialize(True, "output/", "stable_hill")
sim.save_grid = True
sim.end_frame = 30
sim.fps = 10
sim.n_threads = 8
sim.cfl = 0.5
sim.flip_ratio = -0.95
sim.calculate_energy = True
sim.use_sparse = False

sim.elastic_model = matter.ElasticModel.Hencky
sim.E = 5e7
sim.nu = 0.3
sim.rho = 1800
sim.rain = True
sim.rain_rate = 5
sim.rain_penetration_depth = 1
sim.rain_diffusion_rate = 1e-1
# if wet:
#     sim.rho = 2000
sim.gravity = [0, -9.81]

sim.Lx = 2
sim.Ly = 2
matter.sample_particles(sim, 0.01, crop_to_shape=3)

source_path = Path("levelsets/hill_stable_when_dry.ply")
positions = load_ply_positions(source_path)

sim.Np = len(positions)
sim.particles = matter.Particles(sim.Np)
initial_lift = 2  # meters
positions[:, 1] += initial_lift
sim.particles.set_positions(positions)

sim.add_plate(matter.ObjectPlate(0, matter.PlateType.bottom, matter.BC.NoSlip))
sim.add_plate(matter.ObjectPlate(0, matter.PlateType.left, matter.BC.SlipFree))

# INITIAL PARTICLE POSITIONS
# release_path = "levelsets/ETH_HG.vdb"
# release = matter.ObjectVdb(release_path)
# matter.sample_particles_from_vdb(sim, release, 0.18)             # h = 0.431492478463 m
# matter.sample_particles_from_vdb(sim, release, 0.1668627)      # h = 0.400046583858 m
# matter.sample_particles_from_vdb(sim, release, 0.06663595279)  # h = 0.159996934438 m

terrain_path = Path("levelsets/ETH_HG_Scaled_Down_v1.0001.vdb")
sim.add_object(matter.ObjectVdb(str(terrain_path), matter.BC.SlipFree, 0.35, "Terrain"))

sim.plastic_model = matter.PlasticModel.DP
sim.use_pradhana = True
sim.q_prefac = 1.0 / np.sqrt(2.0)
sim.M = np.tan(np.radians(30))
sim.q_cohesion = 1e3

# if wet:
#
#     # PLASTICITY (still Drucker-Prager, tuned for wet soil)
#     sim.M = np.tan(np.radians(20))
#     sim.q_cohesion = 200


sim.simulate()
