# Copyright (C) 2026 Lars Blatny. Released under GPL-3.0 license.

import numpy as np
import matter

sim = matter.Simulation()

if sim.dim != 3:
    raise RuntimeError(
        "This example requires a 3D Matter build. Uncomment THREEDIM in src/tools.hpp "
        "and rebuild."
    )

sim.initialize(True, "output/", "hill_3d")

sim.end_frame = 10
sim.fps = 10
sim.n_threads = 8
sim.cfl = 0.5
sim.flip_ratio = -0.95
sim.reduce_verbose = True
sim.use_sparse = True

# HEAP GEOMETRY (meters):
# The mound is an elliptical paraboloid. Change the radii for its footprint
# and heap_height for its peak height.
heap_radius_x = 0.45
heap_radius_z = 0.45
heap_height = 0.35
heap_center_x = 0.55
heap_center_z = 0.55

# Simulation box around the mound.
sim.Lx = 1.1
sim.Ly = 0.4
sim.Lz = 1.1

# Material properties. Sampling radius controls particle spacing/resolution.
sim.rho = 1800
sampling_radius = 0.03
matter.sample_particles(sim, sampling_radius, ppc=8)

sampled_positions = sim.particles.get_positions()
dx = (sampled_positions[:, 0] - heap_center_x) / heap_radius_x
dz = (sampled_positions[:, 2] - heap_center_z) / heap_radius_z
radial_sq = dx * dx + dz * dz
heap_surface = heap_height * (1 - radial_sq)
inside_heap = (radial_sq < 1) & (sampled_positions[:, 1] < heap_surface)
heap_positions = sampled_positions[inside_heap]
heap_positions[:, 1] += 0.5 * sim.dx

# Keep only soil particles inside the mound and initialize their state.
sim.Np = len(heap_positions)
sim.particles = matter.Particles(sim.Np)
sim.particles.set_positions(heap_positions)

# The mound volume is pi * radius_x * radius_z * height / 2.
sim.particle_volume = (
    0.5 * np.pi * heap_radius_x * heap_radius_z * heap_height / sim.Np
)
sim.particle_mass = sim.rho * sim.particle_volume

# Flat ground only; the hill itself consists entirely of these soil particles.
sim.add_plate(matter.ObjectPlate(
    0, matter.PlateType.bottom, matter.BC.SlipFree, 0.7
))

sim.gravity = [0, -9.81, 0]
sim.elastic_model = matter.ElasticModel.Hencky
sim.plastic_model = matter.PlasticModel.DP
sim.E = 5e5
sim.nu = 0.3
sim.M = np.tan(np.radians(35))
sim.q_cohesion = 0

sim.simulate()
