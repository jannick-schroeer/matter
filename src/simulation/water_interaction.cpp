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
#pragma omp parallel for num_threads(n_threads)
    for(int p = 0; p < Np; p++){
        int c = to_grid_column(particles.x[p]);
        if (particles.x[p](1) >= particles.column_top[c] - rain_penetration_depth * dx)
            particles.wetness[p] = std::min(T(1), particles.wetness[p] + rain_per_step);
    }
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

    T c_raw = rain_diffusion_rate * dt * one_over_dx * one_over_dx;
    // clamp c so we dont give away more than a node has.
#ifdef THREEDIM
    T c = std::clamp(c_raw, T(0), T(0.9 / 6.0));
#else
    T c = std::clamp(c_raw, T(0), T(0.9 / 4.0));
#endif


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

                // helper function for visiting a neighbor
                auto visit_neighbor = [&](unsigned int neighbor){
                    T m_neighbor = grid.mass[neighbor];
                    if (m_neighbor> 0){      // only exchange with nodes that have material
                        // exchange is weighted based on the neighbors mass relative to the nodes mass
                        wetness_delta += (std::min(m_i, m_neighbor) / m_i) * (grid.wetness[neighbor] - wetness);
                    }
                };

                if (i > 0)      visit_neighbor(indNd(i-1,j, k));
                if (i < Nx - 1) visit_neighbor(indNd(i+1,j, k));
                if (j > 0)      visit_neighbor(indNd(i,j-1, k));
                if (j < Ny - 1) visit_neighbor(indNd(i,j+1, k));
#ifdef THREEDIM
                if (k > 0)      visit_neighbor(indNd(i,j,k-1));
                if (k < Nz - 1) visit_neighbor(indNd(i,j,k+1));
#endif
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

} // end diffuseWetness



