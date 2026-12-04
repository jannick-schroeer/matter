# Copyright (C) 2026 Lars Blatny. Released under GPL-3.0 license.  # Identifies the file's copyright and its reuse license.

import numpy as np  # Supplies numerical functions/constants used to define gravity and material parameters.
import matter  # Loads the project's simulation API, models, particles, and boundary/object classes.
import os
import shutil
import subprocess
from pathlib import Path

DIM = matter.Simulation().dim  # Reads the spatial dimension (2D or 3D) used by this build.
def vec(x=0.0, y=0.0, z=0.0):
    return [x, y, z][:DIM]  # Makes a vector with exactly DIM components, dropping z for a 2D build.

sim = matter.Simulation()  # Creates the simulation and its default settings/state.

sim.initialize(True, "output/", "hill_w_mObject")  # Enables file output and sets its directory and run-name prefix.

sim.save_grid = True  # Writes grid data as well as the usual simulation output.
sim.end_frame = 30  # Stops the run at frame 20; together with fps this sets the simulated duration.
sim.fps = 10  # Sets the number of frames per simulated second (20 frames means 2 seconds).
sim.n_threads = 8  # Requests up to eight CPU threads for parallel simulation work.
sim.cfl = 0.5  # Sets the CFL stability factor used to choose the simulation time step.
sim.flip_ratio = -0.95  # Selects the negative-ratio AFLIP/APIC transfer mode; -0.95 strongly favors AFLIP over PIC.

sim.calculate_energy = True  # Computes and stores energy values for particles during the run.

sim.use_sparse = False  # Uses the regular grid; sparse grids are intended for 3D and are not used in this example.

# ELASTICITY
sim.elastic_model = matter.ElasticModel.Hencky
sim.E = 5e7          # 50 MPa: stiff enough for soil, but avoids an impractically small timestep
sim.nu = 0.3         # typical soil Poisson's ratio
sim.rho = 1800       # kg/m^3: moist/dense soil; use 1500-1700 for loose dry soil

# GRAVITY ANGLE [default: gravity is 0]
# Note: sim.gravity is read as a *copy*, so item assignment (sim.gravity[0] = ...) would
# raise instead of persisting - always assign the whole vector at once, which invokes the
# real setter. vec() zero-pads to match the build's dimension (2D or 3D).
# GRAVITY
theta_deg = 0
theta = theta_deg * np.pi / 180
sim.gravity = vec(9.81 * np.sin(theta), -9.81 * np.cos(theta))

# INITIAL PARTICLE POSITIONS
sim.Lx = 6  # Sets the initial material/domain extent along x, in simulation length units (here metres).
sim.Ly = 4  # Sets the initial material/domain extent along y.
k_rad = 0.01  # Sets the particle sampling radius/spacing scale passed to the sampler.
if DIM == 3:
    sim.Lz = 0.2  # Sets the initial extent along z only when this is a 3D build.
matter.sample_particles(sim, k_rad, crop_to_shape=3)  # Generates particles in the initial domain using the chosen sampling scale.

# OPTIONAL: CHANGE INITIAL PARTICLE POSITIONS
positions = sim.particles.get_positions()  # Gets particle coordinates as a NumPy array copy with shape (count, DIM).
positions[:, 0] -= 0.5 * sim.Lx  # Shifts every particle left by half the x extent, centering the material around x=0.
positions[:, 1] += 0.5 * sim.dx  # Raises every particle by half a grid cell to adjust its initial vertical placement.
if DIM == 3:
    positions[:, 2] -= 0.5 * sim.Lz  # Centers the material around z=0 in a 3D build.
sim.particles.set_positions(positions)  # Writes the modified coordinates back to the simulation particles.

# OPTIONAL: INITIAL PARTICLE VELOCITIES
# sim.particles.set_velocities(...)  # Optional: replace ... with an (particle_count, DIM) array of starting velocities.

# OBJECTS AND TERRAINS
sim.add_plate(matter.ObjectPlate(0, matter.PlateType.bottom, matter.BC.NoSlip))  # Adds a bottom wall at coordinate 0 with no-slip contact.
sim.add_plate(matter.ObjectPlate(0, matter.PlateType.left, matter.BC.SlipFree))  # Adds a left wall at coordinate 0 with frictionless/slip-free contact.
if DIM == 3:
    sim.add_plate(matter.ObjectPlate(-0.5 * sim.Lz, matter.PlateType.back, matter.BC.SlipFree))
    sim.add_plate(matter.ObjectPlate(0.5 * sim.Lz, matter.PlateType.front, matter.BC.SlipFree))

box_friction = 0.2  # Sets the object's friction coefficient for contact with particles.
box_force = True  # Enables force calculation/reporting for this object; this adds computation.
box_L = vec(0.2, 0.2, 0.2)  # Sets the box's full side lengths along each active axis.
box_c = vec(1, 5, 0)  # Sets the box center position in each active dimension.
box_v = vec()  # Sets the object's initial velocity to zero in every active dimension.
box_mass = sim.rho * np.prod(box_L)  # Uses the soil density and box volume (area per unit depth in 2D).
scale = 1/5
box2_size = vec(12.17*scale, 3.19*scale, 2.98*scale)
if DIM == 3:
    box2_size[2] = sim.Lz
sim.add_object(matter.MovableBox(
    bc=matter.BC.SlipFree,
    friction=box_friction,
    name="mObject",
    force_calc=box_force,
    size=box2_size,
    center_of_mass=box_c,
    mass=(sim.rho * np.prod(box2_size)),
    linear_velocity=box_v,
))  # Adds a dynamic box that responds to soil contact and is included in visualization output.

sim.add_object(matter.MovableBox(
    bc=matter.BC.SlipFree,
    friction=box_friction,
    name="mObject",
    force_calc=box_force,
    size=box2_size,
    center_of_mass=vec(5, 0.3, 0),
    mass=(sim.rho * np.prod(box2_size)) / 5000,  # Make this box lighter than the soil to see it move more easily.
    linear_velocity=box_v,
))  # Adds a dynamic box that responds to soil contact and is included in visualization output.

# PLASTICITY
sim.plastic_model = matter.PlasticModel.DP   # dry soil: no viscosity yet
sim.use_pradhana = True
sim.q_prefac = 1.0 / np.sqrt(2.0)

# Friction angle phi = 30 degrees
phi_deg = 30
sim.M = np.tan(phi_deg * np.pi / 180.0)      # M = 0.577

# Cohesion: 5-20 kPa for a soil with some clay/silt; 0 for clean dry sand
# sim.q_cohesion = 1e4                         # 10 kPa
sim.q_cohesion = 1e3                         # 10 kPa

sim.simulate()  # Runs the configured simulation through end_frame and writes enabled outputs.

# blender = os.environ.get("BLENDER_EXECUTABLE") or shutil.which("blender")
# if blender is None:
#     raise RuntimeError(
#         "Blender was not found on PATH. Install Blender or set BLENDER_EXECUTABLE "
#         "to its executable path to generate postprocess/visualize.blend."
#     )

# project_root = Path(__file__).resolve().parents[1]
# blender_script = project_root / "postprocess" / "create_blender_scene.py"
# output_directory = Path.cwd() / "output" / "hill_w_mObject"
# subprocess.run(
#     [blender, "--background", "--python", str(blender_script), "--", str(output_directory)],
#     cwd=project_root,
#     check=True,
# )
