# Copyright (C) 2026 Lars Blatny. Released under GPL-3.0 license.

from pathlib import Path

import matter
import numpy as np

wet = True  # Set to True to use wet soil parameters, False for dry soil.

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
sim.end_frame = 20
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
if wet:
    sim.rho = 2000
sim.gravity = [0, -9.81]

sim.Lx = 2
sim.Ly = 2
matter.sample_particles(sim, 0.01, crop_to_shape=3)

source_path = Path("levelsets/particles_f20.ply")
positions = load_ply_positions(source_path)
if positions.shape != (sim.Np, sim.dim):
    raise RuntimeError(
        f"Particle count mismatch: sampled {sim.Np}, loaded {len(positions)} "
        f"from {source_path}"
    )
sim.particles.set_positions(positions)

sim.add_plate(matter.ObjectPlate(0, matter.PlateType.bottom, matter.BC.NoSlip))
sim.add_plate(matter.ObjectPlate(0, matter.PlateType.left, matter.BC.SlipFree))

sim.plastic_model = matter.PlasticModel.DP
sim.use_pradhana = True
sim.q_prefac = 1.0 / np.sqrt(2.0)
sim.M = np.tan(np.radians(30))
sim.q_cohesion = 1e3

if wet:

    # PLASTICITY (still Drucker-Prager, tuned for wet soil)
    sim.M = np.tan(np.radians(20))
    sim.q_cohesion = 200


sim.simulate()
