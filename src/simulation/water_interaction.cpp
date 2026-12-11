// Copyright (C) 2026 Elia Trachsel. This is mine! Released under GPL-3.0 license.

#include "simulation.hpp"


/**
 * Applies rain to particles near the top of each vertical column.
 *
 * Finds the highest particle in each column (x in 2D; x-z in 3D), then
 * increases the wetness of particles within `rain_penetration_depth` of it
 * by `rain_rate * dt`, capped at 1.
 */
void Simulation::applyRain2P(){
    T rain_per_step = rain_rate * dt;

    // helper: that maps a particle to its grid column
    auto to_grid_column = [&](const TV& xp){
        int i = std::clamp(int(std::floor((xp(0) - grid.xc) * one_over_dx)),
                        0,
                        int(Nx) - 1);
#ifdef THREEDIM
        int k = std::clamp(int(std::floor((xp(2) - grid.zc) * one_over_dx)),
                            0,
                            int(Nz) - 1);
        return i * Nz + k;
#else
        return i;
#endif
    };

    // fill with -infinity
    std::fill(particles.column_top.begin(), particles.column_top.end(), std::numeric_limits<T>::lowest());
    // pass 1: fill the actual column_top array
#pragma omp parallel num_threads(n_threads)
    {
        std::vector<T> local(particles.column_top.size(), std::numeric_limits<T>::lowest());
#pragma omp for nowait
        for(int p = 0; p < Np; p++){
            int c = to_grid_column(particles.x[p]);
            local[c] = std::max(local[c], particles.x[p](1));
        }
#pragma omp critical
        for(size_t c = 0; c < local.size(); c++)
            particles.column_top[c] = std::max(particles.column_top[c], local[c]);
    }

    // pass 2: wet the particles near the top of their column
    T applied = 0;
#pragma omp parallel for num_threads(n_threads) reduction(+:applied)
    for(int p = 0; p < Np; p++){
        int c = to_grid_column(particles.x[p]);
        if (particles.x[p](1) >= particles.column_top[c] - rain_penetration_depth * dx) {
            T previous = particles.wetness[p];
            particles.wetness[p] = std::min(T(1), previous + rain_per_step);
            applied += particles.wetness[p] - previous;
        }
    }
    rain_wetness_applied += applied;
}


/**
 * Diffuses wetness across the grid.
 *
 * For each grid node, computes the wetness difference between the node and
 * its neighbors, then updates wetness based on the diffusion rate, timestep,
 * and grid spacing.
 */
void Simulation::diffuseWetness(){

#ifdef WARNINGS
    debug("diffuseWetness");
#endif

    bool vertical = rain_transport == WetnessTransport::Vertical;
    T c_raw = std::max(T(0), (vertical ? 4 : 1) * rain_diffusion_rate * dt * one_over_dx * one_over_dx);
    // clamp c so we dont give away more than a node has.
    constexpr int max_substeps = 32;
    T max_substep_c = vertical ? T(0.5) :
#ifdef THREEDIM
        T(0.9 / 6.0);
#else
        T(0.9 / 4.0);
#endif
    int allowed_substeps = rain_substeps ? max_substeps : 1;
    T effective_c = std::min(c_raw, allowed_substeps * max_substep_c);
    if (c_raw > effective_c && !wetness_rate_cap_warned) {
        std::cout << "Warning: wetness transport step limit reduces the requested diffusion rate." << std::endl;
        wetness_rate_cap_warned = true;
    }
    int substeps = std::max(1, int(std::ceil(effective_c / max_substep_c)));
    T c = effective_c / substeps;
    std::vector<T> original_wetness = grid.wetness;

    for (int step = 0; step < substeps; ++step) {

#ifdef THREEDIM
#pragma omp parallel for collapse(2) num_threads(n_threads)
#else
#pragma omp parallel for num_threads(n_threads)
#endif
    for(int i = 0; i < Nx; i++){
#ifdef THREEDIM
        for(int k = 0; k < Nz; k++){
#else
        // simplifies handling of neighbor indices between 2d and 3d
        int k = -1;
#endif
            for(int j = 0; j < Ny; j++){
#ifdef THREEDIM
                unsigned int index = ind(i,j,k);
#else
                unsigned int index = ind(i,j);
#endif
                T wetness = grid.wetness[index];
                if (grid.mass[index] <= 0 ){
                    // no update
                    grid.wetness_old[index] = wetness;
                    continue;
                } // end if zero grid mass
                T wetness_delta = 0;
                T m_i = grid.mass[index];

                if (!vertical) {
                    auto visit_neighbor = [&](unsigned int neighbor){
                        T m_neighbor = grid.mass[neighbor];
                        if (m_neighbor > 0)
                            wetness_delta += (std::min(m_i, m_neighbor) / m_i) * (grid.wetness[neighbor] - wetness);
                    };
                    if (i > 0) visit_neighbor(indNd(i-1,j,k));
                    if (i < Nx - 1) visit_neighbor(indNd(i+1,j,k));
                    if (j > 0) visit_neighbor(indNd(i,j-1,k));
                    if (j < Ny - 1) visit_neighbor(indNd(i,j+1,k));
#ifdef THREEDIM
                    if (k > 0) visit_neighbor(indNd(i,j,k-1));
                    if (k < Nz - 1) visit_neighbor(indNd(i,j,k+1));
#endif
                } else {
                if (j > 0) {
                    unsigned int below = indNd(i,j-1,k);
                    T m_below = grid.mass[below];
                    if (m_below > 0)
                        wetness_delta -= (std::min(m_i, m_below) / m_i) * wetness * (1 - grid.wetness[below]);
                }
                if (j < Ny - 1) {
                    unsigned int above = indNd(i,j+1,k);
                    T m_above = grid.mass[above];
                    if (m_above > 0)
                        wetness_delta += (std::min(m_i, m_above) / m_i) * grid.wetness[above] * (1 - wetness);
                }
                }
                /* temporarily stores new wetness values.
                 * Will be swapped with wetness in the end of this function.
                 *
                 */
                grid.wetness_old[index] = wetness + c * wetness_delta;
            } // end for j
#ifdef THREEDIM
        } // end for k
#endif
    } // end for i

    // finally swap and restore invariant.
    std::swap(grid.wetness, grid.wetness_old);
    }
    grid.wetness_old.swap(original_wetness);

} // end diffuseWetness



