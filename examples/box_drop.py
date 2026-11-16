# Copyright (C) 2026 Lars Blatny. Released under GPL-3.0 license.
#
# Drop a heavy MovableBox from ~1 m into a 3D granular bed so it sinks through.
# Requires a 3D build (#define THREEDIM in src/tools.hpp).
# Run: PYTHONPATH=build/python python3 examples/box_drop.py
#
# Note: rigid bodies do not collide with plates — only with particles. If the box
# is too heavy it will fall through the floor after clearing the bed.

import numpy as np
import matter

DIM = matter.Simulation().dim
assert DIM == 3, "Rebuild with #define THREEDIM in src/tools.hpp for this example"

def vec(x=0.0, y=0.0, z=0.0):
    return [x, y, z]

sim = matter.Simulation()
sim.initialize(True, "output/", "box_drop")

sim.end_frame = 40   # sink through bed, then rest on the floor plate
sim.fps = 20
sim.n_threads = 8
sim.cfl = 0.5
sim.flip_ratio = -0.95
sim.reduce_verbose = True
sim.use_sparse = True

sim.elastic_model = matter.ElasticModel.Hencky
sim.E = 3e5
sim.nu = 0.3
sim.rho = 1000
sim.gravity = vec(0, -9.81, 0)

# Deep granular bed
sim.Lx = 1.0
sim.Ly = 0.8
sim.Lz = 1.0
matter.sample_particles(sim, 0.02)

positions = sim.particles.get_positions()
positions[:, 0] -= 0.5 * sim.Lx
positions[:, 1] += 0.5 * sim.dx
positions[:, 2] -= 0.5 * sim.Lz
sim.particles.set_positions(positions)

sim.add_plate(matter.ObjectPlate(0, matter.PlateType.bottom, matter.BC.NoSlip, 0.4))

# Heavy cube (was 5 kg in 2D; ~80 kg sinks through without instantly clearing the domain)
box_size = vec(0.25, 0.25, 0.25)
box_center = vec(0.0, 2.0, 1.0)
box_mass = 80.0
sim.add_object(matter.MovableBox(
    matter.BC.SlipFree, 0.05, "movable_box", True,
    box_size, box_center, box_mass,
))

sim.plastic_model = matter.PlasticModel.DP
sim.M = np.tan(18 * np.pi / 180.0)
sim.q_cohesion = 0
sim.use_pradhana = True

print(f"DIM={DIM}, box mass={box_mass} kg")
sim.simulate()
print("Wrote particles + output/box_drop/rigid_movable_box.csv")
