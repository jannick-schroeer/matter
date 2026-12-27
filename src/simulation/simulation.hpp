// Copyright (C) 2024 Lars Blatny. Released under GPL-3.0 license.

#ifndef SIMULATION_HPP
#define SIMULATION_HPP

#include <iostream>
#include <fstream>
#include <sys/stat.h>
#include <sys/types.h>
#include <cmath>
#include <assert.h>
#include <vector>
#include <chrono>
#include <memory>
#include <functional>

#include "../tools.hpp"
#include "../data_structures.hpp"
#include "../block_scan_grid.hpp"
#include "../timer.hpp"
#include "../basal_friction_field.hpp"

#include "../objects/object_general.hpp"
#include "../objects/object_plate.hpp"
#include "../objects/movable/movable_general.hpp"


enum class WetnessTransport { Vertical, Diffuse };
enum class WetnessG2P { Relative, AdditiveDelta };

class Simulation{
public:
  Simulation();
  ~Simulation(){};

  int exit = 0;

  std::function<bool()> interrupt_check = nullptr;

#ifdef THREEDIM
  const unsigned int dim = 3;
#else
  const unsigned int dim = 2;
#endif

  unsigned int n_threads = 1; // number of OMP threads
  unsigned int end_frame = 1; // last frame in the simulation

  std::string setup_file; // an empty string means no file is copied.

  bool is_initialized = false;
  bool save_sim = true;
  bool reduce_verbose = false;
  bool pbc = false;
  bool change_particle_positions = false;
  bool gravity_special = false;
  bool save_grid = false;
  bool save_avg = false;
  bool use_mibf = false;
  bool use_basal_friction_field = false; // use basal_friction_field instead of obj->friction
  bool use_musl = false; // if set to true we use the updated stress in the plasticity projection directly.
  bool use_sparse = false;
  bool calculate_energy = false;
  bool save_rigid_geometry = true; // per-frame world-space OBJ of all movables (movables_fX.obj)

  TV gravity = TV::Zero();

  T max_dt = -1; // negative number means determine it through the elastic wave speed
  T min_dt = 1e-14; // minimum dt, also used to check end of frame, use with caution
  T fps = 1; // frames per second
  T cfl = 0.5; // classical CFL coefficient
  T cfl_elastic = 0.5; // CFL-like coffefficient for elastic wave speed
  T flip_ratio = -0.95; // [0,1]: PIC/FLIP where 1 is FLIP and 0 is PIC. [-1,0): APIC/AFLIP where -1 is AFLIP.
  T rho = 1000; // density
  T gravity_time = 0; // used if gravity_special = true
  // bool no_liftoff = true; // can be used if gravity_special = true
  T Lx = 1;
  T Ly = 1;
#ifdef THREEDIM
  T Lz = 1;
#endif

  // Particle data
  Particles particles;
  unsigned int Np; // number of particles
  unsigned int num_add_pbc_particles; // used for periodic boundary conditions
  T particle_mass;   // constant particle mass
  T particle_volume; // initial particle volume
  T dx; // grid cell size

  // Elastoplasticity
  ElasticModel elastic_model = ElasticModel::Hencky;
  PlasticModel plastic_model = PlasticModel::NoPlasticity;
  HardeningLaw hardening_law = HardeningLaw::ExpoImpl;
  bool use_pradhana = true; // volume correction for Drucker-Prager-based models
  T E = 1e6; // Young's modulus (3D)
  T nu = 0.3; // Poisson's ratio (3D)
  T stress_tolerance = 1e-5; // only used in some models

  // begin rain parameters
  /**
   * Whether rain is enabled.
   *
   * At the beginning of each simulation step, surface particles gain wetness
   * according to `rain_rate`. A particle is considered near the surface if it
   * lies within `rain_penetration_depth` of the highest particle (y-coord) in its
   * horizontal column (x in 2D; x-z in 3D).
   *
   * Particle wetness is then transferred to the grid, where it spreads
   * according to `rain_diffusion_rate`.
   */
  bool rain = false;
  /**
   * Rain intensity: wetness added per second to particles at the surface
   * (each step adds rain_rate * dt, capped at 1).
   *
   * Raising it generally wets the surface faster; its effect on the pattern
   * also depends on transport and saturation.
   */
  T rain_rate = 1.0;

  /**
   * Speed of wetness transport through the grid. It controls how much water
   * a node may hand to its neighbours per step.
   *
   * - Too low: water stays in the thin surface layer where rain is applied.
   * - Higher: water can reach deeper per step, but upper layers may drain
   *   faster (with Vertical transport, water only moves downward).
   * - With AdditiveDelta, large values can cause heavy clamping and water
   *   loss (see g2p.cpp).
   */
  T rain_diffusion_rate = 1e-2;
  /**
   * Direction of wetness transport on the grid.
   *  - Vertical: water only moves downward.
   *  - Diffuse:  water also spreads sideways and upward,
   *              so the rain blurs in all directions.
   */
  WetnessTransport rain_transport = WetnessTransport::Vertical;
  /**
   * Whether to diffuse rain multiple times per simulation step.
   */
  bool rain_substeps = true;
  /**
   * How particles take over the grid's wetness change after transport (G2P).
   *
   * Example: a node of wetness 0.5 holds one wet particle (1.0) and one dry
   * particle (0.0). Transport raises the node to 0.7.
   *
   *  - Relative (default): the node filled 40% of its remaining room, so each
   *    particle fills 40% of its own room. The wet particle stays at 1.0, the
   *    dry one goes to 0.4. It stays in [0,1] with normalized weights and
   *    conserves water when P2G and G2P use the same weights, apart from
   *    floating-point effects and the small denominator safeguard.
   *  - AdditiveDelta: each particle adds the node's absolute change (+0.2).
   *    The wet particle goes to 1.2 and the dry one to 0.2. The clamp then
   *    deletes the excess (and creates water where values fall below 0), so
   *    with strong transport nearly all rain is lost to clamping.
   */
  WetnessG2P rain_g2p = WetnessG2P::Relative;
  /**
   * Maximum depth that rain penetrates below the surface, measured in grid
   * spacings dx.
   */
  T rain_penetration_depth = 1.0;
  // end rain parameters

  // Von Mises:
  T q_max = 100;
  T q_min = 100;
  T p_min = -1e20;

  // Drucker Prager
  T M = 1;
  T q_cohesion = 0;

  /**
  * Fraction of friction lost at full wetness. Independent of softening but increases the chance for yielding.
  */
  T rain_friction_loss = 0.37;
  /**
   * Fraction of cohesion lost at full wetness. Independent of softening but increases the chance for yielding.
   */
  T rain_cohesion_loss = 0.8;

  /**
   * Below you find parameters for controlling softening in DP. Softening adds explosiveness by decreasing M and c further
   * based on the damage the soil has already taken. Damage just measures how much the soil has already yielded.
   * Basically, decreasing M and c increases the chance that damage occurs, and now the chance for damage is further
   * increased when damage has already occurred. Boom explosion.
   *
   * We basically do c_soft = c_wet * exp(-xi_c * damage)
   * A meaningful range for xi is between 0 and 30, where 0 disables softening.
   */
  T xi_M = 0;
  T xi_c = 0;

  /**
   * Further increases xi_c based on the wetness. 0 disables it.
   * Would not recommend going above 2.
   */
  T rain_xi_c_boost = 0;
  /**
   * Factor to control softening (explosiveness) of M in DP. Setting it to 1 disables softening.
   * M_soft = M_wet * (friction_residual + (1 - friction_residual) * exp(-xi_M * damage))
   */
  T friction_residual = 1;
  // Perzyna
  T visc_exponent = 1;
  T visc_time = 0;
  bool use_duvaut_lions_formulation = false;

  // MCC
  T beta = 0;
  T p0 = 1000;

  // mu(I) rheology
  T rho_s = 2500;
  T grain_diameter = 1e-3;
  T I_ref = 0.279;
  T mu_1 = std::tan(20.9*M_PI/180.0);
  T mu_2 = std::tan(32.8*M_PI/180.0);

  // Prefactor for q in plasticity models
  T q_prefac  = 1.0 / std::sqrt(2.0); // q = factor * ||dev(tau)||

  // Objects
  std::vector<std::unique_ptr<ObjectPlate>> plates;
  std::vector<std::unique_ptr<ObjectGeneral>> objects;

  // Terrain data, used if use_basal_friction_field is true
  BasalFrictionField basal_friction_field;

  // Sampling index to account for multiple objects or boxes
  std::vector<int> sampling_start_idx;

  // Functions
  void initialize(bool save = true, std::string dir = "output/", std::string name = "dummy");
  void simulate();
  void saveInfo();
  void saveTiming();
  void saveAvgData();
  void computeAvgData(TM& volavg_cauchy, TM& volavg_kirchh, T& Javg);
  void saveParticleData(std::string extra = "");
  void saveForces();
  void saveRigidBodies();
  void saveObjectManifest();
  void resolveObjectCollisions();
  void saveGridData(std::string extra = "");
  void createDirectory();
  void advanceStep();
  void updateDt();
  void resizeGrid();
  void remeshFixed(unsigned int extra_nodes);
  void remeshFixedInit(unsigned int sfx, unsigned int sfy, unsigned int sfz);
  void remeshFixedCont();
  void P2G();
  void applyRain2P();
  void diffuseWetness();
  void explicitEulerUpdate();
  void G2P();
  void deformationUpdate();
  void MUSL();
  void positionUpdate();
  void PBCAddParticles1D();
  void PBCAddParticles(unsigned int safety_factor);
  void PBCDelParticles();
  void plasticity(unsigned int p, unsigned int & plastic_count, TM & Fe_trial);
  void moveObjects();
  void boundaryCollision(T mi, int index, TV Xi, TV& vi);
  void overwriteGridVelocity(TV Xi, TV& vi);
  void checkMomentumConservation();
  void checkMassConservation();
  void addExternalParticleGravity();
  std::pair<TMX, TMX> createExternalGridGravity();
  T calculateBulkModulus();
  TM NeoHookeanPiola(TM & Fe);
  TM HenckyPiola(TM & Fe);

  void getParticlesMinMax();
  void markActiveBlocksScan();
  void resetSparseGridScan();
  void P2GSparseScan();
  void explicitEulerUpdateSparseScan();
  void G2PSparseScan();

private:
  T rain_wetness_applied = 0;
  T wetness_clamp_added = 0;
  T wetness_clamp_removed = 0;
  unsigned long long wetness_clamp_below_count = 0;
  unsigned long long wetness_clamp_above_count = 0;
  bool wetness_rate_cap_warned = false;

  unsigned int current_time_step = 0;
  unsigned int frame = 0;

  T time = 0;
  T runtime_p2g = 0;
  T runtime_g2p = 0;
  T runtime_euler = 0;
  T runtime_defgrad = 0;
  T runtime_total = 0;

  T final_time;
  T frame_dt;
  T dt;

  std::string sim_name;
  std::string directory;
 
  T wave_speed; // elastic wave speed
  T mu; // shear modulus
  T lambda; // first Lame parameter
  T K; // bulk modulus
  T fac_Q; // for mu(I) rheology

  TV gravity_final; // used if gravity_special = true

  // Prefactors for plasticity models
  T d_prefac;    // gamma    = factor * ||dev(eps)||
  T e_mu_prefac; // q        = factor * ||dev(eps)||
  T f_mu_prefac; // q^tr - q = factor * dt * gamma_dot

  // Precomputations
  T one_over_dx;
  T one_over_dx_square;
  T apicDinverse;

  // Grid handling and remeshing
  BlockScanGrid scan_sparse_grid;
  Grid grid;
  unsigned int Nx, Ny;
#ifdef THREEDIM
  unsigned int Nz;
#endif
  unsigned int grid_nodes;

#ifdef THREEDIM
  inline unsigned int ind(unsigned int i, unsigned int j, unsigned int k){
    return (i*Ny + j) * Nz + k; 
  }
#else
  inline unsigned int ind(unsigned int i, unsigned int j){
      return (i*Ny + j); 
  }
#endif

  /**
   * Returns the flattened grid index for a 2D or 3D grid node.
   * In 2D, `k` is ignored.
   */
    inline unsigned int indNd(unsigned int i, unsigned int j, unsigned int k) {
#ifdef THREEDIM
      return ind(i, j, k);
#else
      return ind(i, j);
#endif
  }

  T min_x_init;
  T max_x_init;
  T Nx_init;
  T low_x_init;
  T high_x_init;

  T min_y_init;
  T max_y_init;
  T Ny_init;
  T low_y_init;
  T high_y_init;

#ifdef THREEDIM
  T min_z_init;
  T max_z_init;
  T Nz_init;
  T low_z_init;
  T high_z_init;
#endif
}; // end Simulation class

// These functions are not used anymore (now done in plasticity.cpp):
inline TM Simulation::NeoHookeanPiola(TM & Fe){
    return mu * (Fe - Fe.transpose().inverse()) + lambda * std::log(Fe.determinant()) * Fe.transpose().inverse();
} // end NeoHookeanPiola

inline TM Simulation::HenckyPiola(TM & Fe){
    Eigen::JacobiSVD<TM> svd(Fe, Eigen::ComputeFullU | Eigen::ComputeFullV);
    TA sigma = svd.singularValues().array(); 
    TM logSigma = sigma.abs().log().matrix().asDiagonal();
    TM invSigma = sigma.inverse().matrix().asDiagonal();
    TM dPsidF = svd.matrixU() * ( 2*mu*invSigma*logSigma + lambda*logSigma.trace()*invSigma ) * svd.matrixV().transpose();
    return dPsidF;
} // end HenckyPiola

#endif  // SIMULATION_HPP
