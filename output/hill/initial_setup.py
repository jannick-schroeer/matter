# Copyright (C) 2026 Lars Blatny. Released under GPL-3.0 license.

import numpy as np
import matter

sim = matter.Simulation()

if sim.dim != 2:
    raise RuntimeError("This hill example requires a 2D Matter build.")

sim.initialize(True, "output/", "hill")

sim.end_frame = 20
sim.fps = 10
sim.n_threads = 8
sim.cfl = 0.5
sim.flip_ratio = -0.95
sim.reduce_verbose = True

# HEAP GEOMETRY (meters):
# heap_width is the base width; heap_height is the peak height.
# heap_center_x places the peak within the simulation domain.
heap_width = 1.2
heap_height = 0.5
heap_center_x = heap_width / 2
sim.Lx = heap_width
sim.Ly = heap_height

# Material properties used when particle masses are initialized.
sim.rho = 1800

# Sampling radius controls particle spacing/resolution, not hill dimensions.
# Smaller values create more particles and take longer to simulate.
matter.sample_particles(sim, 0.01, ppc=4)

sampled_positions = sim.particles.get_positions()
half_width = heap_width / 2
heap_surface = heap_height * (
    1 - np.abs(sampled_positions[:, 0] - heap_center_x) / half_width
)
inside_heap = (heap_surface > 0) & (sampled_positions[:, 1] < heap_surface)
heap_positions = sampled_positions[inside_heap]
heap_positions[:, 1] += 0.5 * sim.dx

# Resample the particle state to keep every particle inside the triangular heap.
sim.Np = len(heap_positions)
sim.particles = matter.Particles(sim.Np)
sim.particles.set_positions(heap_positions)

# Use the heap's actual area so its particle mass matches the material density.
sim.particle_volume = (0.5 * heap_width * heap_height) / sim.Np
sim.particle_mass = sim.rho * sim.particle_volume

# The only solid boundary is the flat ground; the heap is the simulated material.
sim.add_plate(matter.ObjectPlate(
    0, matter.PlateType.bottom, matter.BC.SlipFree, 0.7
))

sim.gravity = [0, -9.81]
sim.elastic_model = matter.ElasticModel.Hencky
sim.plastic_model = matter.PlasticModel.DP
sim.E = 5e5
sim.nu = 0.3
sim.M = np.tan(np.radians(35))
sim.q_cohesion = 0

sim.simulate()
